"""Turn IMAS-DD path data into ``vaft.plot`` view models.

This module is the only place in VAFT that knows both the data paths and the
shape of the plotting view models.  Renderers stay data-object free
and the ``plot_*`` adapters of every namespace stay thin: they
normalize their input into ``(label, object)`` entries, call
:func:`build_model` here, and hand the result to the registered renderer.

A *recipe* declares how to read one canonical plot out of an object that
answers IMAS Data Dictionary dotted paths.  Every read goes through
:mod:`vaft.plot.backend.access`, which dispatches on the object -- an OMAS
``ODS`` today, a native IMAS entry through ``vaft.imas`` -- so one recipe
serves every data model.  The recipes mirror the ``required_paths`` that
:mod:`vaft.plot.registry` publishes, so the declared data requirements and
the actual reads cannot drift apart.

A ``CallableRecipe`` computes its view instead of reading it.  Each one
declares the paths its builder and helpers read (``reads``) and how it reads
them (``backend``): a *neutral* builder goes through the accessor
only and is handed any data model as it is; an *OMAS-bound* one hands the
object to ``vaft.omas`` / ``vaft.process`` functions written for an ODS --
they write, deep-copy or subscript it -- so a non-OMAS namespace converts the
IDS such a plot declares before calling them (see ``vaft.imas``), and
``reason`` names the helper.  Those imports are function-local; nothing here
imports ``omas`` or ``imas`` at module level.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import re
from types import MappingProxyType
import warnings
from typing import Any, Iterable, Mapping, Sequence
from xml.sax.saxutils import unescape

import dataclasses

import numpy as np

# One shared non-mutating accessor, dispatched on the object: a plain
# ``ods[...]`` read would materialise a missing OMAS path in the caller's ODS.
from vaft.plot.backend.access import array as _array, count as _count, get as _get, has as _has

from vaft.machine_mapping.conventions import cylindrical_to_cartesian
from vaft.plot.intent import palette
from vaft.plot.presentation import EQUILIBRIUM_ROLE
from vaft.plot.models import (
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
    ReferenceLine,
    ReferenceSlope,
    Series,
    Spectrogram,
    SpectrogramTrack,
    TextPanel,
)
from vaft.plot.display import PSI_STYLES, channel_label, figure_title, resolve_display
from vaft.plot.selection import ACTIVE, ALL, INBOARD, OUTBOARD, SIGNAL_PRESETS, UNCLASSIFIED, VALID
from vaft.plot.registry import get_spec
from vaft.data.atomic import format_species
from vaft.data.spectroscopy import (
    describe_available,
    matches,
    parse_emission_term,
    parse_line_label,
)

from vaft.formula.statistics import noise_band, rms
from vaft.validation.validity import VALIDITY_VALID, is_condemned, record_from_mask

__all__ = [
    "CallableRecipe",
    "ChoiceDeclaration",
    "CoordinateDeclaration",
    "FieldRecipe",
    "GeometryRecipe",
    "LineRecipe",
    "PanelRecipe",
    "ProfileRecipe",
    "RECIPES",
    "SequenceDeclaration",
    "required_ids",
    "SpectrogramRecipe",
    "build_model",
    "expand_template",
    "is_lazy_ods",
    "materialise_reads",
    "materialises_for_builder",
    "diagnoses_itself",
    "entry_supports",
    "missing_required_path",
]

# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ODS path helpers
# ---------------------------------------------------------------------------


def _container_of(template: str, marker: str = "{i}") -> str:
    """``"pf_active.coil.{i}.current.data"`` -> ``"pf_active.coil"``."""
    head, _, _ = template.partition("." + marker)
    return head


def _resolve_indices(
    ods: Any, template: str, requested: Iterable[int] | int | None, marker: str = "{i}"
) -> list[int]:
    if isinstance(requested, int):
        return [requested]
    if requested is not None:
        return [int(item) for item in requested]
    return list(range(_count(ods, _container_of(template, marker))))


#: Where a channel's human identifier lives, in the order they are tried.
_IDENTIFIER_LEAVES = ("identifier", "name")


def _channel_identifiers(ods: Any, container: str, count: int) -> list[str]:
    """The identifier of each channel in ``container``, blank where unnamed."""
    identifiers = []
    for index in range(count):
        label = ""
        for leaf in _IDENTIFIER_LEAVES:
            value = _get(ods, f"{container}.{index}.{leaf}")
            if value not in (None, ""):
                label = str(value)
                break
        identifiers.append(label)
    return identifiers


def _channel_positions(ods: Any, container: str, count: int):
    """``(r, z)`` of each channel, as arrays with ``nan`` where absent.

    Flux loops store a list of points (``position.0.r``) while probes store a
    single point (``position.r``); both spellings are read here so callers do
    not need to know which diagnostic they hold.
    """
    r_values, z_values = [], []
    for index in range(count):
        r = z = np.nan
        for prefix in (f"{container}.{index}.position", f"{container}.{index}.position.0"):
            candidate_r = _get(ods, f"{prefix}.r")
            candidate_z = _get(ods, f"{prefix}.z")
            if candidate_r is not None and candidate_z is not None:
                try:
                    r = float(np.asarray(candidate_r, dtype=float).ravel()[0])
                    z = float(np.asarray(candidate_z, dtype=float).ravel()[0])
                except (IndexError, TypeError, ValueError):
                    r = z = np.nan
                break
        r_values.append(r)
        z_values.append(z)
    return np.asarray(r_values, dtype=float), np.asarray(z_values, dtype=float)


def _resolve_selection(
    ods: Any,
    template: str,
    selection: Any,
    marker: str = "{i}",
    fallbacks: Sequence[str] = (),
) -> list[int]:
    """Resolve the public ``selection=`` contract to ODS channel indices.

    ``None`` or ``"all"`` selects every channel; an ``int`` or a sequence of
    ints selects those indices; a ``str`` resolves as a named physical preset
    first and then as an exact identifier; a sequence of ``str`` resolves as
    identifiers.  Anything unresolved raises, naming what was available --
    fuzzy matching would let a typo silently plot the wrong diagnostic.
    """
    container = _container_of(template, marker)
    count = _count(ods, container)
    if selection is None or (isinstance(selection, str) and selection in SIGNAL_PRESETS):
        # A signal preset names every channel here; which of them carry a
        # usable signal is decided once the traces exist (_keep_by_signal).
        return list(range(count))
    if isinstance(selection, (int, np.integer)) and not isinstance(selection, bool):
        return [int(selection)]

    if isinstance(selection, (bool, np.bool_)):
        raise TypeError(
            f"selection must be indices, identifiers or a preset; got {selection!r}"
        )
    terms = [selection] if isinstance(selection, str) else list(selection)
    if all(isinstance(term, (int, np.integer)) and not isinstance(term, bool)
           for term in terms):
        return [int(term) for term in terms]

    identifiers = _channel_identifiers(ods, container, count)
    lookup: dict[str, int] = {}
    ambiguous: set[str] = set()
    for index, name in enumerate(identifiers):
        if not name:
            continue
        if name in lookup:
            ambiguous.add(name)
        else:
            lookup[name] = index
    indices: list[int] = []
    for term in terms:
        if not isinstance(term, str):
            raise TypeError(
                "selection must be indices or identifiers, not a mixture; "
                f"got {term!r}"
            )
        preset = _resolve_preset(
            ods, container, count, term, (template, *fallbacks)
        )
        if preset is not None:
            indices.extend(preset)
            continue
        if term in ambiguous:
            raise ValueError(
                f"identifier {term!r} names more than one channel of "
                f"{container}; select it by index instead"
            )
        if term in lookup:
            indices.append(lookup[term])
            continue
        known = ", ".join(sorted(name for name in identifiers if name)) or "none"
        raise ValueError(
            f"unknown selection {term!r} for {container}; "
            f"supported presets: {', '.join(selection_presets())}; "
            f"available identifiers: {known}"
        )
    # Keep the caller's order, as an integer selection does; a preset
    # contributes its own channels in ODS order.  Repeats collapse to their
    # first appearance so overlapping terms stay predictable.
    return list(dict.fromkeys(indices))


def _channel_passes_signal_preset(
    ods: Any, y_path: str, index: int, values: np.ndarray, selection: Any, validity: Any = None,
) -> bool:
    """The :func:`_keep_by_signal` rule for one channel read directly."""
    preset = ACTIVE if selection is None else selection
    if not isinstance(preset, str) or preset not in SIGNAL_PRESETS or preset == ALL:
        return True
    if validity is None:
        code, mask = _validity_of(ods, y_path, index)
        if is_condemned(record_from_mask(code, mask)):
            return False
    if preset == ACTIVE:
        finite = values[np.isfinite(values)]
        return finite.size > 0 and bool(np.any(finite != 0.0))
    return True


def _keep_by_signal(traces: list, selection: Any, validity: Any = None) -> list:
    """Apply a signal preset to built traces (``vaft.plot.selection``).

    The default, ``active``, keeps channels flagged valid whose trace carries a
    non-zero finite sample; ``valid`` keeps flagged-valid channels whatever
    they read; ``all`` keeps everything.  An explicit selection -- indices,
    identifiers, a region preset -- is what the caller named and is returned
    untouched, invalid channels included, for the renderer to mark.

    Selection decides which channels are requested; ``validity=`` decides how
    flagged data inside them are drawn.  When the caller states
    a ``validity=`` mode, that mode owns the flags: a condemned channel is no
    longer dropped here but reaches the renderer, which shows it demoted
    (``show``), leaves it out (``mask``) or draws it plainly (``ignore``).
    ``active`` still drops a channel with no signal.  Without ``validity=``
    the presets keep their behaviour: condemned channels are left out.
    """
    preset = ACTIVE if selection is None else selection
    if not isinstance(preset, str) or preset not in SIGNAL_PRESETS or preset == ALL:
        return traces
    kept = []
    for trace in traces:
        if validity is None and trace.is_invalid_channel:
            continue
        if preset == ACTIVE:
            y = np.asarray(trace.y, dtype=float)
            finite = y[np.isfinite(y)]
            if finite.size == 0 or not np.any(finite != 0.0):
                continue
        kept.append(trace)
    return kept


def _channel_carries_signal(ods: Any, candidates: Sequence[str], index: int) -> bool:
    """Whether a channel's trace has a finite non-zero sample -- what ``active`` keeps."""
    try:
        array = _first_array(ods, tuple(candidates), i=index)
    except ValueError:
        return False
    if array is None or array.ndim != 1:
        return False
    finite = array[np.isfinite(array)]
    return finite.size > 0 and bool(np.any(finite != 0.0))


def _channel_has_data(ods: Any, candidates: Sequence[str], index: int) -> bool:
    """Whether this channel actually carries the signal being plotted.

    A representative must be a real measurement: the channel nearest the
    midplane is no use if it recorded nothing, so an empty one is passed over
    rather than returned and drawn blank.

    The question is answered exactly as :func:`_first_array` answers it when it
    builds the trace -- every candidate spelling of the path, and a usable 1D
    array -- so a channel can never be chosen here and then decline to draw, or
    be passed over while the plot would happily have shown it.
    """
    try:
        array = _first_array(ods, tuple(candidates), i=index)
    except ValueError:
        return False
    return array is not None and array.ndim == 1 and bool(np.isfinite(array).any())


def _resolve_preset(
    ods: Any, container: str, count: int, term: str, candidates: Sequence[str]
):
    """Resolve a named physical region preset, or ``None`` if not one.

    The region comes from :func:`vaft.plot.selection.classify_regions`, which
    infers this family's own inboard/outboard divider from its geometry.  A
    preset that names a real region but matches no channel here still resolves
    -- to nothing -- rather than falling through to the identifier lookup and
    reporting an unknown selection.
    """
    from vaft.plot.selection import (
        PRESETS,
        REGION_PRESETS,
        classify_regions,
        radial_divider,
        representative_index,
    )

    if term not in PRESETS or term in SIGNAL_PRESETS:
        return None
    r_values, z_values = _channel_positions(ods, container, count)
    split = radial_divider(r_values)
    if not split:
        raise ValueError(
            f"{container} has no inboard/outboard split -- its channels sit at "
            f"one radius -- so {term!r} does not apply to it; select by index "
            "or identifier instead"
        )
    regions = classify_regions(r_values, split=split)

    if term in REGION_PRESETS:
        return [index for index, region in enumerate(regions) if region == term]

    # A representative names the one channel that best stands for its region.
    region = next(
        (name for name in (INBOARD, OUTBOARD) if term.startswith(name)), None
    )
    if region is None:
        raise ValueError(f"preset {term!r} names no physical region")
    candidates = [
        index
        for index, name in enumerate(regions)
        if name == region and _channel_has_data(ods, candidates, index)
    ]
    chosen = representative_index(z_values, candidates)
    if chosen is None:
        raise ValueError(
            f"no usable {region} channel of {container} can represent "
            f"{term!r}; the region is empty or carries no data in this input"
        )
    return [chosen]


def selection_presets() -> tuple[str, ...]:
    """The named physical presets this build understands."""
    from vaft.plot.selection import PRESETS

    return PRESETS


def _selection_option(options: dict) -> Any:
    """Read ``selection=``, honouring the deprecated ``channels=`` spelling."""
    selection = options.get("selection")
    channels = options.get("channels")
    if selection is not None:
        if channels is not None:
            raise TypeError(
                "pass either selection= or the deprecated channels=, not both"
            )
        return selection
    if channels is not None:
        warnings.warn(
            "channels= is deprecated; use selection=, which takes the same "
            "indices and also accepts identifiers and named physical presets. "
            "Removed in 0.10.0.",
            DeprecationWarning,
            stacklevel=6,
        )
    return channels


def _squeeze_energy_band(values: np.ndarray | None, *, where: str) -> np.ndarray | None:
    """Reduce a ``(energy_band, time)`` trace to the 1D series renderers expect.

    IMAS stores soft X-ray ``brightness.data`` as ``(energy_band, time)``, and
    older VEST ODS files used ``(time, 1)``.  Both carry a single band, so both
    reduce to one trace; several real bands need the caller to pick one.
    """
    if values is None or values.ndim <= 1:
        return values
    if values.shape[0] == 1:
        return values[0]
    if values.shape[-1] == 1:
        return values[..., 0]
    raise ValueError(
        f"{where} holds {values.shape[0]} energy bands; select one before plotting."
    )


def _first_array(
    ods: Any, candidates: Sequence[str], **substitutions: Any
) -> np.ndarray | None:
    """The first candidate path that holds a usable 1D trace.

    Diagnostics that store the same physical signal under different IDS leaves --
    soft X-rays under ``brightness`` here and ``power`` elsewhere -- give the
    recipe a candidate list rather than forcing one spelling.  A candidate whose
    trace holds several real energy bands is not usable as-is; the remaining
    candidates are still tried, and its error is raised only when nothing else
    provides the signal (so the caller learns *why* rather than "not available").
    """
    multi_band_error: ValueError | None = None
    for candidate in candidates:
        path = candidate.format(**substitutions) if substitutions else candidate
        array = _array(ods, path)
        if array is None:
            continue
        try:
            return _squeeze_energy_band(array, where=path)
        except ValueError as error:
            multi_band_error = error
    if multi_band_error is not None:
        raise multi_band_error
    return None


def _first_time(
    ods: Any, candidates: Sequence[str], **substitutions: Any
) -> np.ndarray | None:
    for candidate in candidates:
        path = candidate.format(**substitutions) if substitutions else candidate
        array = _array(ods, path)
        if array is not None:
            return _squeeze_energy_band(array, where=path)
    return None


def _channel_label(ods: Any, template: str, index: int, fallback: str) -> str:
    if not template:
        return fallback
    name = _get(ods, template.format(i=index, j=0))
    return fallback if name in (None, "") else str(name)


def diagnoses_itself(name: str) -> bool:
    """Whether plot ``name`` explains its own absent data.

    A recipe that is a plain path read builds a model with no series in it when
    the path is absent, and the renderer then draws an empty figure -- no lines,
    no error, nothing to say why. Those need
    :func:`vaft.omas.plotting.render` to speak for them.

    ``CallableRecipe`` builders and ``PanelRecipe`` do not: they raise their own,
    more specific diagnoses ("only DCON writes energy_perturbed", "none of the
    panels ... have data"), and speaking over those would make the error worse.

    The recipe dataclasses are defined below this function, so the tuple is built
    per call rather than at import.
    """
    path_driven = (
        LineRecipe,
        ProfileRecipe,
        GeometryRecipe,
        FieldRecipe,
        SpectrogramRecipe,
        PowerSpectrumRecipe,
    )
    return not isinstance(RECIPES.get(name), path_driven)


def missing_required_path(ods: Any, name: str) -> str | None:
    """The first required path of plot ``name`` that ``ods`` cannot supply.

    ``None`` means the plot can be built. This is the single place that decides
    availability, so :func:`available_plots` and the guard in
    :func:`vaft.omas.plotting.render` cannot disagree about what an object holds.
    """
    spec = get_spec(name)
    recipe = RECIPES.get(name)
    if isinstance(recipe, PanelRecipe):
        # A composite is only available when at least one of its panels is.
        if any(entry_supports(ods, member) for member in recipe.members):
            return None
        return " or ".join(recipe.members)
    reason = _unmet_data_condition(recipe, name, ods)
    if reason is not None:
        return reason
    if not spec.required_paths:
        if spec.ids and any(_has(ods, root) for root in spec.ids):
            return None
        return " or ".join(spec.ids) if spec.ids else name
    # A leaf a recipe knows an alternative spelling for is satisfied by either:
    # `equilibrium_profile_pprime` reads `dpressure_dpsi` or `pprime`, and the
    # spec lists only the first.
    fallbacks = tuple(getattr(recipe, "fallback_y_paths", ()) or ())
    for template in spec.required_paths:
        alternatives = (template,) + fallbacks if fallbacks else (template,)
        if any(_path_has_data(ods, option) for option in alternatives):
            continue
        return template
    return None


def _unmet_data_condition(recipe: Any, name: str, ods: Any) -> str | None:
    """The reason a recipe's own predicate refuses this input, or ``None``.

    A plot may need something no path expresses -- probes spread around the
    torus, say.  The predicate is asked before the paths so that
    a recipe declaring no ``required_paths`` still gets one, and a failure
    inside it is reported as a failure rather than dressed up as
    unavailability: an unreadable input and a broken predicate are different
    facts, and a catalog that reported the second as the first would hide it.
    """
    predicate = getattr(recipe, "available", None)
    if predicate is None:
        return None
    try:
        return predicate(ods) or None
    except Exception as error:  # noqa: BLE001 - one bad predicate must not end the catalog
        import logging

        logging.getLogger(__name__).warning(
            "the availability check for %s failed: %s", name, error
        )
        return f"an availability check that failed: {type(error).__name__}: {error}"


class _ZeroIndices(dict):
    """``str.format_map`` source that fills any placeholder it is asked for.

    Required paths mostly index one array of structures, but the camera views
    reach three deep (``channel.{i}.detector.{j}.frame.{k}``). Anything past
    ``{i}`` is probed at 0 rather than enumerated.
    """

    def __missing__(self, key: str) -> int:
        return 0


def _path_has_data(ods: Any, template: str) -> bool:
    """Whether ``template`` -- plain or index-templated -- resolves to a value."""
    if "{" not in template:
        return _holds_data(_get(ods, template))
    container = _container_of(template)
    total = _count(ods, container)
    if total == 0:
        return False
    # A present container is not enough: the leaf itself must exist for at
    # least one index, otherwise the adapter would build an empty model.
    return any(
        _holds_data(_get(ods, template.format_map(_ZeroIndices(i=index))))
        for index in range(total)
    )


def _holds_data(value: Any) -> bool:
    """Whether a read value is data, not absence.

    An empty array is absence: OMAS keeps ``[]`` for a channel that was never
    filled where a native IDS reports no value at all, and a plot built on it
    would draw nothing -- the very case the availability check exists to
    refuse.  Both representations therefore answer alike.
    """
    if value is None:
        return False
    if isinstance(value, (str, bytes)):
        return True
    if isinstance(value, (np.ndarray, list, tuple)):
        return len(value) > 0
    return True


def entry_supports(ods: Any, name: str) -> bool:
    """Whether ``ods`` holds the data the plot ``name`` needs."""
    return missing_required_path(ods, name) is None


def required_ids(name: str) -> tuple[str, ...]:
    """Top-level IDS names plot ``name`` reads, in declaration order.

    A leaf plot declares them on its spec; a composite reads whatever its
    members read.  This is what a namespace that loads selectively (a shot
    from the database) asks for before it loads anything.
    """
    spec = get_spec(name)
    recipe = RECIPES.get(name)
    names: list[str] = list(spec.ids)
    if isinstance(recipe, PanelRecipe):
        for member in recipe.members:
            for root in required_ids(member):
                if root not in names:
                    names.append(root)
    return tuple(names)


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Abscissa:
    """One quantity a line plot can be drawn against.

    ``paths`` are read exactly as ``y_path`` is -- ``{i}`` substituted per
    channel, or gathered per slice for a slice-indexed recipe -- so a sibling
    is only ever offered where it shares the ordinate's own grid and nothing
    is interpolated.  ``time`` and ``index`` are built from the recipe itself
    (:func:`_abscissa_of`) and need no declaration.
    """

    name: str
    paths: tuple[str, ...] = ()
    label: str = ""
    unit: str = ""


@dataclass(frozen=True)
class LineRecipe:
    """How to read a ``LineSeries`` from an ODS.

    ``index`` selects what the ``{i}`` in ``y_path`` iterates:

    ``none``
        the path is complete and yields one trace;
    ``channel``
        each index is a separate diagnostic channel and becomes its own trace;
    ``time_slice``
        each index is a time slice holding one scalar, gathered into one trace.
    """

    y_path: str
    x_paths: tuple[str, ...] = ()
    index: str = "none"
    y_label: str = ""
    y_unit: str = ""
    x_label: str = "Time"
    x_unit: str = "s"
    scale: float = 1.0
    label_path: str = ""
    weight_path: str = ""
    #: Alternative spellings of ``y_path``, tried in order when it holds no data.
    #: Diagnostics whose signal lives under different IDS leaves across sources
    #: (soft X-rays under ``brightness`` here, ``power`` elsewhere) list them here.
    fallback_y_paths: tuple[str, ...] = ()
    #: Optional scalar ODS path (e.g. ``"tf.r0"``) whose value divides ``y_path``.
    #: Missing or zero divides by 1.0 rather than raising or producing inf/nan.
    divide_by_path: str = ""
    title: str = ""
    #: Display sign policy: ``canonical`` draws the stored sign
    #: exactly; ``intuitive`` multiplies the whole plotted object by one
    #: ``+1``/``-1`` so its dominant response is positive, and says so in the
    #: title when it flipped.  Set on quantities whose sign is a convention
    #: (plasma current, diamagnetic flux, toroidal field), never on an
    #: intrinsically positive one.
    orientation: str = "canonical"
    #: Sibling quantities this plot may be drawn against besides time and the
    #: sample index, each sampled on the ordinate's own grid.
    abscissae: tuple[Abscissa, ...] = ()


@dataclass(frozen=True)
class ProfileRecipe:
    """How to read a ``Profile1D`` from an ODS."""

    y_path: str
    coordinate_paths: dict[str, str] = field(default_factory=dict)
    #: How a declared coordinate leaf becomes the coordinate it is named for,
    #: by coordinate name: ``"square"`` draws the square of the
    #: leaf, for a leaf that stores the coordinate's square root (the DD
    #: ``grid.rho_pol_norm`` is sqrt(psi_N), so ``psi_norm`` squares it).  A
    #: coordinate not named here is drawn as stored.  The axis is always
    #: labelled with the coordinate's name, so the value drawn must be it.
    coordinate_forms: dict[str, str] = field(default_factory=dict)
    default_coordinate: str = "rho_tor_norm"
    slice_container: str = ""
    index: str = "time_slice"
    y_label: str = ""
    y_unit: str = ""
    label_path: str = ""
    fallback_y_paths: tuple[str, ...] = ()
    #: Display sign policy, as on :class:`LineRecipe`.  A profile
    #: whose sign is a convention rather than a measurement -- everything the
    #: COCOS of the source decides -- can be drawn with its dominant response
    #: positive, per entry, so two machines stored in opposite conventions are
    #: comparable in one axes.  The data is untouched and the title says so.
    orientation: str = "canonical"


#: Where a sensor's poloidal angle comes from: ``geometric`` is
#: measured about the layout's centre; ``stored`` reads the IDS
#: ``poloidal_angle``, which on VEST is the probe's *orientation* (3*pi/2 for
#: every +Bz probe) and so collapses to one abscissa there.
ANGLE_SOURCES = ("geometric", "stored")

#: The abscissae of a spatial plot: height, or the poloidal angle about a centre.
SPATIAL_COORDINATES = ("z", "theta")


@dataclass(frozen=True)
class ChannelProfileRecipe:
    """How to read a sensor array's values at one time against sensor position.

    One point per channel of ``y_path`` (``{i}``), sampled at the stored
    time nearest ``time=`` (:func:`resolve_time_sample`); the positions come
    from the channel's ``position`` node.  ``coordinate="z"`` draws the
    inboard and outboard sensors as two panels, split by the family's own
    radial divider; ``"theta"`` draws one panel against the poloidal angle
    about the layout centre (:func:`vaft.process.magnetics.magnetics_sensor_centre`,
    ``centre=`` overrides it).
    """

    y_path: str
    time_paths: tuple[str, ...]
    coordinates: tuple[str, ...] = SPATIAL_COORDINATES
    default_coordinate: str = "z"
    y_label: str = ""
    y_unit: str = ""
    label_path: str = ""
    fallback_y_paths: tuple[str, ...] = ()
    orientation: str = "canonical"
    title: str = ""
    index: str = "channel"


@dataclass(frozen=True)
class GeometryRecipe:
    """How to read a ``GeometryLayers`` stack from an ODS."""

    #: ``(kind, r_template, z_template, container, label_template, style)``
    layers: tuple[tuple[str, str, str, str, str, dict], ...]
    x_label: str = "R [m]"
    y_label: str = "Z [m]"
    title: str = ""
    #: Annotate each point of a ``points`` layer with its channel index, so a
    #: sensor in the view can be named in ``selection=`` without a lookup.
    annotate_indices: bool = False
    #: ``GeometryLayer.role`` of every layer: ``"equilibrium"`` for a view of
    #: the plasma itself, whose outline must not size a canvas.
    role: str = ""


@dataclass(frozen=True)
class FieldRecipe:
    """How to read a ``Field2D`` from an ODS."""

    r_path: str
    z_path: str
    value_path: str
    value_label: str = ""
    boundary_paths: tuple[str, str] = ()
    title: str = ""
    values_order: str = "zr"
    #: The quantities this map can draw, keys of
    #: :data:`EQUILIBRIUM_FIELDS`; empty for a map with a single fixed value.
    fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class EquilibriumField:
    """One quantity an equilibrium 2-D map can draw.

    ``updater`` names the :mod:`vaft.omas` function that writes ``leaf`` when
    a slice does not store it; the builder runs it on a private copy, so the
    caller's ODS is never written.  ``styles`` is the field's own style
    vocabulary: the flux map has three readings (:data:`PSI_STYLES`), a
    scalar field has one.
    """

    name: str
    leaf: str
    label: str
    unit: str
    styles: tuple[str, ...] = ("filled",)
    updater: str = ""
    #: A 1-D flux function mapped onto the grid at display time, for a
    #: quantity the data dictionary gives no 2-D leaf to store.
    mapped_from: str = ""


#: The quantities ``equilibrium_field_2d`` draws, in offer order.  ``psi`` is
#: the only one an EFIT export stores; the rest are derived from it and from
#: the 1-D profiles it indexes.
EQUILIBRIUM_FIELDS: dict[str, EquilibriumField] = {
    field.name: field
    for field in (
        EquilibriumField("psi", "psi", "Poloidal Flux", "Wb", PSI_STYLES),
        EquilibriumField(
            "j_tor", "j_tor", "Toroidal Current Density", "A/m^2",
            updater="update_equilibrium_profiles_2d_j_tor",
        ),
        # The DD defines no ``profiles_2d.pressure``, so this one is mapped
        # where it is drawn rather than written into an ODS -- on the slice's
        # own psi grid, never an assumed uniform one.
        EquilibriumField(
            "pressure", "pressure", "Pressure", "Pa",
            mapped_from="profiles_1d.pressure",
        ),
        EquilibriumField(
            "b_field_r", "b_field_r", "Radial Field B_R", "T",
            updater="update_equilibrium_profiles_2d_b_field",
        ),
        EquilibriumField(
            "b_field_z", "b_field_z", "Vertical Field B_Z", "T",
            updater="update_equilibrium_profiles_2d_b_field",
        ),
        EquilibriumField(
            "b_field_tor", "b_field_tor", "Toroidal Field B_phi", "T",
            updater="update_equilibrium_profiles_2d_b_field",
        ),
    )
}

EQUILIBRIUM_FIELD_NAMES = tuple(EQUILIBRIUM_FIELDS)

#: What a poloidal map may draw over the field: the machine's parts, plus the
#: boundary and axis that belong to the equilibrium itself.
POLOIDAL_OVERLAYS = ("coils", "passive", "wall", "boundary", "axis", "x_points", "d_r_sep")

#: The machine context every poloidal map carries unless the caller says
#: otherwise; an equilibrium field adds its own boundary and axis to it.
DEFAULT_POLOIDAL_OVERLAYS = ("coils", "wall")

#: What the composed machine view may draw.  It has no field of its own, so
#: no boundary or axis; the diagnostics it places are one name.
MACHINE_DIAGNOSTICS = (
    "magnetics", "thomson_scattering", "charge_exchange", "soft_x_rays",
    "interferometer", "langmuir_probes",
)
MACHINE_OVERLAYS = ("coils", "passive", "wall", "diagnostics", *MACHINE_DIAGNOSTICS,
                    "coils_non_axisymmetric", "ec_launchers", "nbi", "equilibrium_section")
DEFAULT_MACHINE_OVERLAYS = ("coils", "passive", "wall", "diagnostics")


def _shared_machine_source(ods: Any, options: Mapping[str, Any], families: tuple[str, ...]
                           ) -> tuple[Any, tuple[str, ...], Mapping[str, Any] | None]:
    """Resolve the geometry source, family selection and manifest of a composed view."""
    chosen = options.get("geometry_families")
    if chosen is not None:
        families = (chosen,) if isinstance(chosen, str) else tuple(chosen)
    geometry_data = options.get("geometry_data", ods)
    manifest = options.get("geometry_manifest")
    if geometry_data is not ods and manifest is None:
        raise ValueError("separate geometry_data requires geometry_manifest provenance")
    return geometry_data, families, manifest


def _shared_machine_view(ods: Any, view: str, options: Mapping[str, Any],
                         families: tuple[str, ...]) -> GeometryLayers | Geometry3DLayers:
    """Use one source registry for selected families in composed machine plots."""
    from vaft.plot.machine_geometry import machine_geometry_view

    geometry_data, families, manifest = _shared_machine_source(ods, options, families)
    return machine_geometry_view(
        geometry_data, view, families=families, manifest=manifest,
        axis_length=float(options.get("axis_length", 0.25)),
    )


def _stored_undrawable_families(ods: Any, options: Mapping[str, Any],
                                families: tuple[str, ...]) -> list[str]:
    """Selected families whose records are stored but drew nothing in the view."""
    from vaft.plot.machine_geometry import machine_geometry_registry

    if not families:
        return []
    geometry_data, families, manifest = _shared_machine_source(ods, options, families)
    return sorted({record.family for record in
                   machine_geometry_registry(geometry_data, families=families, manifest=manifest)})


def _machine_view_title(base: str, shared: GeometryLayers | Geometry3DLayers) -> str:
    return base + shared.title.removeprefix("Machine geometry")


def _exclude_crossshot_equilibrium(ods: Any, options: Mapping[str, Any]) -> bool:
    """Do not put a foreign-shot equilibrium in the fixture's machine context."""
    manifest = options.get("geometry_manifest") or {}
    if options.get("geometry_data", ods) is not ods:
        return False
    if manifest.get("kind") != "cross-shot-diagnostic-fixture":
        comment = _get(ods, "dataset_description.ids_properties.comment")
        return isinstance(comment, str) and "Cross-shot composite fixture" in comment
    reference = manifest.get("geometry_reference", {}).get("source_shot")
    sources = [source for source in manifest.get("sources", {}).values()
               if "equilibrium" in source.get("ids", ())]
    return len(sources) != 1 or sources[0].get("source_shot") != reference


@dataclass(frozen=True)
class SpectrogramRecipe:
    """How to read a ``Spectrogram`` from an ODS."""

    signal_path: str
    fallback_signal_paths: tuple[str, ...] = ()
    time_paths: tuple[str, ...] = ()
    container: str = ""
    label_path: str = ""
    value_label: str = "Magnitude"


@dataclass(frozen=True)
class PowerSpectrumRecipe:
    """How to read a ``PowerSpectrum`` from an ODS."""

    signal_path: str
    fallback_signal_paths: tuple[str, ...] = ()
    time_paths: tuple[str, ...] = ()
    container: str = ""
    label_path: str = ""
    value_label: str = "PSD"


#: How a computed view reads its input.  ``NEUTRAL``: every read
#: goes through :mod:`vaft.plot.backend.access` or a ``vaft.omas`` helper that
#: reads through :mod:`vaft.ods_access` (both dispatch on the object), so an
#: OMAS ODS, a native IMAS entry and a lazy remote handle are all handed to the
#: builder as they are.
#: ``OMAS_BOUND``: the builder passes the object to a helper that writes,
#: deep-copies or subscripts an OMAS ODS, so a convertible input is converted
#: first (:func:`_ods_for_callable`).
NEUTRAL = "neutral"
OMAS_BOUND = "omas"
BACKENDS = (NEUTRAL, OMAS_BOUND)


#: ``CallableRecipe.time_axis`` of a builder that resolves ``time=`` itself.
OWN_TIME = "own"


@dataclass(frozen=True)
class ChoiceDeclaration:
    """A choice option a computed view declares: its vocabulary and its default.

    ``options`` is what the builder accepts, in offer order; ``default`` is what
    it applies when the option is not passed, one of ``options`` (or ``None``
    when nothing is applied).  :func:`coordinate_options_for`,
    :func:`choice_options_for`, the option validator, discovery and the
    controls all read this one declaration, so a computed view's ``coordinate=``
    is offered exactly as a path-driven profile's is.
    """

    default: Any
    options: tuple[Any, ...]
    #: When the option is sent at all: {other option: values}, as a
    #: control's applies_to -- a profile gradient's reference_length
    #: applies only while no convention is chosen.
    applies_to: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", tuple(self.options))
        object.__setattr__(self, "applies_to", {k: tuple(v) for k, v in self.applies_to.items()})
        if not self.options:
            raise ValueError("a ChoiceDeclaration offers at least one option")
        if self.default is not None and self.default not in self.options:
            raise ValueError(f"default {self.default!r} is not one of {self.options}")


#: The declaration of a computed view's ``coordinate=``.
CoordinateDeclaration = ChoiceDeclaration


@dataclass(frozen=True)
class SequenceDeclaration:
    """A categorical sequence a computed view declares: states that are not times.

    ``option`` is the keyword one state is drawn with (``stage=``),
    ``states`` the integer values it accepts in order and ``labels`` the text
    of each.  ``default`` is the state the static call draws, ``None`` when
    the static call draws no state of it (the full figure); ``coordinate``
    names what the states are.  Discovery publishes it as the plot's
    sequence, so the slice control, the GUI player and ``animation=True``
    walk these states exactly as they walk stored slices -- with the values
    the states themselves, and ``time=`` a fixed option beside them.
    """

    option: str
    states: tuple[int, ...]
    labels: tuple[str, ...]
    label: str = ""
    default: int | None = None
    coordinate: str = "stage"
    #: Option values the sequence cannot be walked with, as ``{option:
    #: values}``: ``animation=True`` refuses them up front.
    refused_with: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "refused_with", {k: tuple(v) for k, v in self.refused_with.items()})
        object.__setattr__(self, "states", tuple(int(v) for v in self.states))
        object.__setattr__(self, "labels", tuple(str(v) for v in self.labels))
        if len(self.states) < 2 or len(set(self.states)) != len(self.states):
            raise ValueError("a SequenceDeclaration needs at least two distinct states")
        if len(self.labels) != len(self.states):
            raise ValueError(f"one label per state: {len(self.labels)} for {len(self.states)}")
        if self.default is not None and self.default not in self.states:
            raise ValueError(f"default {self.default!r} is not one of {self.states}")


@dataclass(frozen=True)
class CallableRecipe:
    """A plot whose extraction needs real computation, not just path reads.

    ``builder(ods, **options)`` returns the view model.  Used for composed views
    and for models derived through :mod:`vaft.omas` processing helpers.

    ``available(ods)`` answers a requirement that no path can express -- two
    probes at *distinct* toroidal angles, say.  It returns the
    reason the input cannot serve the plot, or ``None`` when it can, and
    :func:`missing_required_path` consults it after the declared paths, so
    discovery never advertises a plot that would then raise.

    ``reads`` are the IMAS-DD path templates the builder and every helper it
    calls read (``{i}``/``{j}`` for an enumerated index, a digit for a fixed
    one; leaves, never containers).  It is a declaration for ``dd_*`` and the
    completeness tests, not a gate: availability stays with the registry
    spec's ``required_paths`` and ``available``.  ``backend`` is one of
    :data:`BACKENDS`; an OMAS-bound recipe names in ``reason`` the helper that
    binds it, a neutral one carries no reason.
    """

    builder: Any
    description: str = ""
    available: Any = None
    reads: tuple[str, ...] = ()
    backend: str = OMAS_BOUND
    reason: str = ""
    #: ``True`` for a builder that overlays every entry: it is handed the
    #: ``(label, object)`` sequence, each object prepared as a single-entry
    #: builder's would be, instead of the first object alone.
    multi_entry: bool = False
    #: What ``time=`` means to this plot: ``""`` -- nothing, the plot has no
    #: instant to choose and ``time=`` is refused; :data:`OWN_TIME` -- the
    #: builder resolves ``time=`` itself, on its own time base; otherwise the
    #: array of structures ``time_slice=`` indexes (``equilibrium.time_slice``),
    #: and :func:`build_model` snaps ``time=`` to the nearest of its elements.
    time_axis: str = ""
    #: ``True`` for a builder that reads ``time_range=`` and windows its time
    #: history to it; otherwise the option is refused (:func:`takes_time_range`)
    #: rather than accepted and ignored.
    windowed: bool = False
    #: The ``coordinate=`` the builder accepts (:class:`CoordinateDeclaration`),
    #: or ``None`` for a view that takes none.
    coordinates: "ChoiceDeclaration | None" = None
    #: Other choice options the builder declares, by option name; each must be
    #: an option of the schema (:mod:`vaft.plot.backend.options`).
    choices: Mapping[str, "ChoiceDeclaration"] = field(default_factory=dict)
    #: A categorical sequence of states that are not times
    #: (:class:`SequenceDeclaration`), or ``None``.
    sequence: "SequenceDeclaration | None" = None

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"CallableRecipe.backend must be one of {BACKENDS}; got {self.backend!r}")
        if self.backend == NEUTRAL and self.reason:
            raise ValueError("a neutral CallableRecipe carries no reason; reason names an OMAS-bound helper")
        object.__setattr__(self, "reads", tuple(self.reads))


@dataclass(frozen=True)
class PanelRecipe:
    """A composite built from other canonical plots, one per panel.

    ``member_defaults`` are renderer keyword arguments applied to every member
    beneath whatever the caller passes.  A member the input cannot support is
    omitted and the grid shrinks; the members that remain keep their declared
    order, so what is drawn is always in a known order.
    """

    members: tuple[str, ...]
    ncols: int = 1
    share_x: bool = True
    suptitle: str = ""
    member_defaults: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The recipe table: one entry per canonical vaft.plot renderer
# ---------------------------------------------------------------------------

_MAGNETICS_TIME = ("magnetics.time",)
_EQ_TIME = ("equilibrium.time",)

# --- NBI source terms ------------------------------------------------------
#
# These read `core_sources`, not `nbi`: the beam's *effect* on the plasma is a
# source term, while the `nbi` IDS describes the hardware. The NBI entry is
# found by its identifier rather than by position, because `core_sources` holds
# every source a run computed and nothing fixes the beam's index.

#: `core_source_identifier` index for neutral beam injection.
_NBI_SOURCE_INDEX = 2


def _nbi_source_index(ods, **options):
    """Position of the NBI entry in ``core_sources.source``.

    ``source=`` names one explicitly; otherwise the identifier decides. Raising
    here with the indices that *are* present beats returning an empty plot.
    """
    explicit = options.get("source")
    if explicit is not None:
        return int(explicit)
    count = _count(ods, "core_sources.source")
    found = []
    for index in range(count):
        if _get(ods, f"core_sources.source.{index}.identifier.index") == _NBI_SOURCE_INDEX:
            return index
        name = _get(ods, f"core_sources.source.{index}.identifier.name")
        if name:
            found.append(f"{index}:{name}")
    raise ValueError(
        "no neutral-beam entry in core_sources"
        + (f"; this ODS holds {', '.join(found)}" if found else " (it holds no sources)")
        + ". Map a NUBEAM result with vaft.machine_mapping.core_sources first."
    )


def _build_nbi_profile(ods, *, field, y_label, y_unit, heading, **options):
    """One `core_sources` NBI profile against its own radial grid."""
    source = _nbi_source_index(ods, **options)
    base = f"core_sources.source.{source}.profiles_1d"
    count = _count(ods, base)
    if not count:
        raise ValueError(f"core_sources.source.{source} carries no profiles_1d")
    if options.get("time") is not None:
        index = resolve_slice_option(
            ods, base, time=options["time"], time_slice=options.get("time_slice")
        )
    else:
        index = int(options.get("time_slice", 0))
    if index >= count:
        raise ValueError(
            f"time_slice {index} is out of range; core_sources.source.{source} "
            f"has {count}"
        )
    slice_base = f"{base}.{index}"
    values = _array(ods, f"{slice_base}.{field}")
    if values is None:
        raise ValueError(
            f"{field} is not in this ODS at {slice_base}. A hydrogen run has no "
            "fusion channels, and a NUBEAM result maps only what it produced."
        )
    rho = _array(ods, f"{slice_base}.grid.rho_tor_norm")
    if rho is None:
        raise ValueError(f"no rho_tor_norm grid at {slice_base}.grid")

    return Profile1D(
        series=(Series(x=rho, y=values, label=heading),),
        coordinate_label=r"$\rho_{tor,norm}$",
        y_label=y_label,
        y_unit=y_unit,
        title=heading,
    )


def _nbi_profile_builder(**spec):
    def builder(ods, **options):
        return _build_nbi_profile(ods, **spec, **options)

    return builder


_NBI_SCOPE_READS = ("nbi.code.name", "nbi.code.parameters")
_NBI_SCOPE_FIELDS = {
    "extracted_power": ("extracted_electrical_power_W", "Extracted electrical power", "W", "kW"),
    "extraction_voltage": ("extraction_voltage_V", "Extraction voltage", "V", "kV"),
    "beam_current": ("beam_current_A", "Beam current", "A", "A"),
    "suppression_current": ("suppression_current_A", "Suppression current", "A", "A"),
    "trigger": ("trigger_V", "Scope trigger", "V", "V"),
    "ch5": ("ch5_scope_V", "CH5 raw scope input", "V", "V"),
    "ch8": ("ch8_scope_V", "CH8 raw scope input", "V", "V"),
}


def _nbi_scope_provenance(ods: Any) -> dict[str, Any]:
    if _get(ods, "nbi.code.name") == "vaft.machine_mapping.nbi":
        try:
            source = json.loads(_get(ods, "nbi.code.parameters", ""))
        except (TypeError, ValueError):
            return {}
        if isinstance(source, dict) and isinstance(source.get("shot"), int) and source.get("sha256"):
            return source
    return {}


def _nbi_scope_available(ods: Any) -> str | None:
    if not _nbi_scope_provenance(ods):
        return "no audited scope provenance; map a VEST NBI shot with vaft.machine_mapping.nbi"
    return None


def _build_nbi_scope(entries: Sequence[tuple[str, Any]], **options: Any) -> LineSeries:
    from vaft.machine_mapping.nbi import load_nbi_scope

    key, heading, unit, default_unit = _NBI_SCOPE_FIELDS[options.get("field") or "extracted_power"]
    window = _range_option(options, "time_range")
    smooth = _smooth_option(options, Abscissa("time"))
    x_display = resolve_display("s", unit=options.get("xunit") or "ms")
    y_display = resolve_display(unit, unit=options.get("yunit") or default_unit)
    traces = []
    clocks = set()
    for index, (entry_label, ods) in enumerate(entries):
        source = _nbi_scope_provenance(ods)
        if not source:
            raise ValueError(_nbi_scope_available(ods))
        shot = source["shot"]
        reference = options.get("time_reference") or (
            "archive" if source.get("time_reference") == "scope_trigger" else "nominal"
        )
        scope = load_nbi_scope(shot, filedb_root=options.get("filedb_root"), time_reference=reference)
        if scope["provenance"]["sha256"] != source["sha256"]:
            raise ValueError(f"NBI scope provenance differs from the mapped archive for shot {shot}")
        trace_label = f"#{shot}" if not entry_label or entry_label == str(index) else entry_label
        trace = Series(x=scope["time_s"], y=scope[key], label=trace_label)
        if smooth is not None:
            trace = _smoothed_trace(trace, smooth)
        trace = _windowed(trace, window)
        if trace is not None and np.isfinite(trace.y).any():
            clocks.add(reference)
            traces.append(_apply_display(trace, x_scale=x_display.scale, y_scale=y_display.scale))
    if not traces:
        raise ValueError("No finite NBI scope samples in the requested time range")
    if len(clocks) != 1:
        raise ValueError("NBI scope traces use different clocks; choose one time_reference for the overlay")
    clock_label = "Scope-trigger time" if "archive" in clocks else "Nominal discharge time"
    return LineSeries(
        series=tuple(traces), x_label=clock_label, x_unit=x_display.unit,
        y_label=heading, y_unit=y_display.unit, title=options.get("title") or f"NBI {heading.lower()}",
        x_limits=options.get("x_limits"), display=y_display,
    )


_NBI_DAQ_READS = (
    *_NBI_SCOPE_READS, "dataset_description.data_entry.pulse", "dataset_description.data_entry.machine",
)


def _nbi_daq_shot(ods: Any) -> int | None:
    if _get(ods, "nbi.code.name") == "vaft.machine_mapping.nbi.legacy_daq":
        try:
            shot = json.loads(_get(ods, "nbi.code.parameters", "")).get("shot")
        except (TypeError, ValueError, AttributeError):
            shot = None
        if isinstance(shot, int) and shot > 0:
            pulse = _pulse_number(ods)
            if pulse is not None and pulse != shot:
                raise ValueError(f"NBI DAQ provenance shot {shot} differs from the ODS pulse {pulse}")
            return shot
    machine = _get(ods, "dataset_description.data_entry.machine")
    return _pulse_number(ods) if not machine or str(machine).strip().casefold() == "vest" else None


def _nbi_daq_available(ods: Any) -> str | None:
    from vaft.machine_mapping.nbi import nbi_daq_channels

    try:
        shot = _nbi_daq_shot(ods)
    except ValueError as exc:
        return str(exc)
    if shot is None or not nbi_daq_channels(shot):
        return "no audited legacy NBI DAQ mapping for this VEST pulse"
    return None


def _build_nbi_daq(entries: Sequence[tuple[str, Any]], **options: Any) -> LineSeries:
    from vaft.formula.constants import PA_PER_TORR
    from vaft.machine_mapping.nbi import load_nbi_daq

    requested = options.get("channel")
    selection = None if requested is None else str(requested).strip().casefold()
    x_display = resolve_display("s", unit=options.get("xunit") or "ms")
    window = _range_option(options, "time_range")
    smooth = _smooth_option(options, Abscissa("time"))
    traces = []
    code_and_name = None
    unit = None
    for index, (entry_label, ods) in enumerate(entries):
        shot = _nbi_daq_shot(ods)
        if shot is None:
            raise ValueError("NBI DAQ needs a mapped VEST NBI ODS or its data-entry pulse number")
        channels = load_nbi_daq(shot, filedb_root=options.get("filedb_root"))["channels"]
        if selection is None:
            preferred = 138 if 138 in channels else next(iter(channels), None)
            selection = str(preferred) if preferred is not None else None
        matched = next((
            (code, item) for code, item in channels.items()
            if selection in (str(code), item["name"])
        ), None)
        if matched is None:
            choices = ", ".join(f"{code} ({item['name']})" for code, item in channels.items())
            raise ValueError(f"NBI DAQ channel {selection!r} is unavailable for #{shot}; available: {choices or 'none'}")
        code, item = matched
        code_and_name = (code, item["name"])
        calibrated = item.get("calibrated")
        native_unit = calibrated["unit"] if calibrated else "raw"
        y = calibrated["data"] if calibrated else item["raw_data"]
        label = f"#{shot}" if not entry_label or entry_label == str(index) else entry_label
        trace = Series(x=item["time_s"], y=y, label=label)
        if smooth is not None:
            trace = _smoothed_trace(trace, smooth)
        trace = _windowed(trace, window)
        if trace is None or not np.isfinite(trace.y).any():
            continue
        if unit is not None and native_unit != unit:
            raise ValueError("NBI DAQ cannot overlay raw and calibrated traces on one axis; plot those shots separately")
        unit = native_unit
        traces.append(trace)
    if not traces:
        raise ValueError("No finite NBI DAQ samples in the requested time range")

    storage_unit, storage_scale = ("Pa", PA_PER_TORR) if unit == "Torr" else (unit, 1.0)
    y_display = resolve_display(
        storage_unit,
        unit=options.get("yunit") or unit,
        data=np.concatenate([trace.y for trace in traces]) * storage_scale
        if options.get("yunit") == "auto" else None,
    )
    code, name = code_and_name
    heading = name.replace("_", " ").capitalize()
    return LineSeries(
        series=tuple(
            _apply_display(trace, x_scale=x_display.scale, y_scale=y_display.scale * storage_scale)
            for trace in traces
        ),
        x_label="VEST time", x_unit=x_display.unit, y_label=heading, y_unit=y_display.unit,
        title=options.get("title") or f"NBI {heading.lower()} (DAQ {code})",
        x_limits=options.get("x_limits"), display=y_display,
    )


# ---------------------------------------------------------------------------
# What the computed views read: the templates their builders and
# helpers touch, shared where several builders share a helper.
# ---------------------------------------------------------------------------

_WALL_LIMITER_READS = (
    "wall.description_2d.0.limiter.unit.{i}.outline.r",
    "wall.description_2d.0.limiter.unit.{i}.outline.z",
)
_WALL_VESSEL_READS = (
    "wall.description_2d.0.vessel.unit.{i}.annular.outline_inner.r",
    "wall.description_2d.0.vessel.unit.{i}.annular.outline_outer.r",
    "wall.description_2d.0.vessel.unit.{i}.annular.centreline.r",
    "wall.description_2d.0.vessel.unit.{i}.element.{j}.outline.r",
)


def _element_reads(base: str) -> tuple[str, ...]:
    """What :func:`_element_outlines` reads under ``base`` (a coil or a loop)."""
    return tuple(
        f"{base}.element.{{j}}.geometry.{leaf}"
        for leaf in ("outline.r", "outline.z", "rectangle.r", "rectangle.z", "rectangle.width", "rectangle.height")
    )


_PF_COIL_READS = _element_reads("pf_active.coil.{i}") + ("pf_active.coil.{i}.name",)
_PF_PASSIVE_READS = _element_reads("pf_passive.loop.{i}")
_CAMERA_FRAME_READS = (
    "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
    "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
)


def _impa_reads(*quantities: str) -> tuple[str, ...]:
    """What the IMPA builders read: the probe with an ``impa:`` identifier on either node."""
    reads: list[str] = []
    for node in ("magnetics.b_field_tor_probe", "magnetics.b_field_pol_probe"):
        reads += [f"{node}.{{i}}.identifier", f"{node}.{{i}}.name"]
        for quantity in quantities:
            reads += [f"{node}.{{i}}.{quantity}.data", f"{node}.{{i}}.{quantity}.time"]
    return (*reads, "magnetics.time")


def _nbi_reads(field: str) -> tuple[str, ...]:
    return (
        "core_sources.source.{i}.identifier.index",
        "core_sources.source.{i}.identifier.name",
        "core_sources.source.{i}.profiles_1d.{j}.grid.rho_tor_norm",
        f"core_sources.source.{{i}}.profiles_1d.{{j}}.{field}",
    )


def _geometry_reads(*names: str) -> tuple[str, ...]:
    """The outline and label templates of the named ``GeometryRecipe`` entries."""
    reads: list[str] = []
    for name in names:
        for _kind, r_template, z_template, _container, label_template, _style in RECIPES[name].layers:
            reads += [r_template, z_template]
            if "." in label_template:
                reads.append(label_template)
    return tuple(reads)


def _topview_reads() -> tuple[str, ...]:
    """What :func:`_topview_diagnostic_layers` reads for every diagnostic family."""
    reads: list[str] = []
    for container, _label, kind, _style in _TOPVIEW_DIAGNOSTICS:
        if kind == "segments":
            for point in ("first_point", "second_point"):
                reads += [f"{container}.{{i}}.line_of_sight.{point}.r", f"{container}.{{i}}.line_of_sight.{point}.phi"]
        elif kind == "rings":
            # an axisymmetric loop: radius (top) and height (3-D), no phi
            reads += [f"{container}.{{i}}.position.{{j}}.r", f"{container}.{{i}}.position.{{j}}.z"]
        elif container in _LISTED_POSITIONS:
            reads += [f"{container}.{{i}}.position.{{j}}.r", f"{container}.{{i}}.position.{{j}}.phi"]
        else:
            reads += [f"{container}.{{i}}.position.r", f"{container}.{{i}}.position.phi"]
    # The shared machine-space registry reads these IDS paths for all views.
    # Each family is declared in its DD shape: charge exchange stores time
    # traces, the others static coordinates; only interferometer reflects.
    for container, leaf in (("thomson_scattering.channel", ""), ("charge_exchange.channel", ".data"),
                            ("langmuir_probes.embedded", "")):
        reads += [f"{container}.{{i}}.position.{coordinate}{leaf}" for coordinate in ("r", "z", "phi")]
        reads.append(f"{container}.{{i}}.name")
    for container, endpoints in (("interferometer.channel", ("first_point", "second_point", "third_point")),
                                 ("soft_x_rays.channel", ("first_point", "second_point"))):
        for endpoint in endpoints:
            for coordinate in ("r", "z", "phi"):
                reads.append(f"{container}.{{i}}.line_of_sight.{endpoint}.{coordinate}")
        reads += [f"{container}.{{i}}.name", f"{container}.{{i}}.identifier"]
    for coordinate in ("r", "z", "phi"):
        reads += [f"ec_launchers.beam.{{i}}.launching_position.{coordinate}",
                  f"nbi.unit.{{i}}.beamlets_group.{{j}}.position.{coordinate}"]
    reads += ["ec_launchers.beam.{i}.steering_angle_pol", "ec_launchers.beam.{i}.steering_angle_tor",
              "ec_launchers.beam.{i}.name", "nbi.unit.{i}.name",
              "dataset_description.data_entry.machine", "dataset_description.data_entry.pulse",
              # _exclude_crossshot_equilibrium recognises the composite fixture by its comment.
              "dataset_description.ids_properties.comment"]
    return tuple(dict.fromkeys(reads))


#: The EFIT constraint families vaft.omas.efit_quality reads, per slice.
_EFIT_CONSTRAINT_READS = tuple(
    f"equilibrium.time_slice.{{i}}.constraints.{family}.{leaf}"
    for family in ("bpol_probe.{j}", "flux_loop.{j}", "pf_current.{j}", "pressure.{j}")
    for leaf in ("measured", "measured_error_upper", "reconstructed", "chi_squared", "weight", "source", "exact")
) + (
    # The kinetic pressure points carry where they sit.
    "equilibrium.time_slice.{i}.constraints.pressure.{j}.position.psi",
    "equilibrium.time_slice.{i}.constraints.pressure.{j}.position.rho_tor_norm",
) + tuple(
    f"equilibrium.time_slice.{{i}}.constraints.{family}.{leaf}"
    for family in ("ip", "diamagnetic_flux")
    for leaf in ("measured", "measured_error_upper", "reconstructed", "chi_squared", "weight")
) + (
    "equilibrium.time_slice.{i}.constraints.b_field_tor_vacuum_r.measured",
    "equilibrium.time_slice.{i}.constraints.b_field_tor_vacuum_r.measured_error_upper",
    "equilibrium.time_slice.{i}.convergence.iterations_n",
    "equilibrium.time_slice.{i}.convergence.grad_shafranov_deviation_value",
    "equilibrium.time_slice.{i}.time",
    "equilibrium.time",
    "equilibrium.code.parameters",
)

#: The wall-mode basis and impedance helpers (vaft.omas.process_wrapper) read
#: the conductor tables and the coupling matrices.
_WALL_MODE_READS = (
    *_PF_PASSIVE_READS, *_PF_COIL_READS,
    "pf_active.coil.{i}.current.data", "pf_active.coil.{i}.current.time",
    "pf_active.coil.{i}.identifier", "pf_active.coil.{i}.resistance",
    "pf_active.coil.{i}.element.{j}.area", "pf_active.coil.{i}.element.{j}.turns_with_sign",
    "pf_active.coil.{i}.element.{j}.geometry.geometry_type",
    "pf_passive.loop.{i}.identifier", "pf_passive.loop.{i}.name",
    "pf_passive.loop.{i}.resistance", "pf_passive.loop.{i}.resistivity",
    "pf_passive.loop.{i}.element.{j}.area", "pf_passive.loop.{i}.element.{j}.identifier",
    "pf_passive.loop.{i}.element.{j}.turns_with_sign",
    "pf_passive.loop.{i}.element.{j}.geometry.geometry_type",
    "pf_passive.code.parameters", "pf_passive.ids_properties.comment",
    "pf_passive.ids_properties.provenance.node.{i}.path",
    "pf_active.ids_properties.comment",
    "em_coupling.mutual_passive_active", "em_coupling.mutual_passive_passive",
    "em_coupling.code.parameters", "em_coupling.ids_properties.comment",
    "wall.description_2d.0.limiter.type.index",
    *_WALL_LIMITER_READS,
)

_MAGNETICS_SENSOR_READS = (
    "magnetics.time",
    "magnetics.flux_loop.{i}.flux.data", "magnetics.flux_loop.{i}.flux.time",
    "magnetics.flux_loop.{i}.flux.validity", "magnetics.flux_loop.{i}.flux.validity_timed",
    "magnetics.flux_loop.{i}.name",
    "magnetics.flux_loop.{i}.position.{j}.r", "magnetics.flux_loop.{i}.position.{j}.z",
    "magnetics.b_field_pol_probe.{i}.field.data", "magnetics.b_field_pol_probe.{i}.field.time",
    "magnetics.b_field_pol_probe.{i}.field.validity", "magnetics.b_field_pol_probe.{i}.field.validity_timed",
    "magnetics.b_field_pol_probe.{i}.name", "magnetics.b_field_pol_probe.{i}.poloidal_angle",
    "magnetics.b_field_pol_probe.{i}.position.r", "magnetics.b_field_pol_probe.{i}.position.z",
)

#: The plasma-onset finders (vaft.omas.discharge_timing / find_breakdown_onset)
#: read the current, the UV lines and the summary's time convention.
_ONSET_READS = (
    "magnetics.ip.{i}.data", "magnetics.ip.{i}.time",
    "magnetics.ip.{i}.validity", "magnetics.ip.{i}.validity_timed", "magnetics.time",
    "spectrometer_uv.time",
    "spectrometer_uv.channel.{i}.processed_line.{j}.intensity.data",
    "spectrometer_uv.channel.{i}.processed_line.{j}.intensity.time",
    "spectrometer_uv.channel.{i}.processed_line.{j}.intensity.validity",
    "spectrometer_uv.channel.{i}.processed_line.{j}.intensity.validity_timed",
    "spectrometer_uv.channel.{i}.processed_line.{j}.label",
    "spectrometer_uv.channel.{i}.processed_line.{j}.wavelength_central",
    "summary.code.parameters",
)

_COIL_3D_READS = tuple(
    f"coils_non_axisymmetric.coil.{{i}}.conductor.0.elements.{point}.{axis}"
    for point in ("start_points", "end_points") for axis in ("r", "phi", "z")
) + ("coils_non_axisymmetric.coil.{i}.name",)


def _core_profile_field_reads(quantity: str) -> tuple[str, ...]:
    return (
        "equilibrium.time",
        "equilibrium.time_slice.{i}.time",
        "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
        "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
        "equilibrium.time_slice.{i}.profiles_2d.0.psi",
        "equilibrium.time_slice.{i}.global_quantities.psi_axis",
        "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
        "equilibrium.time_slice.{i}.profiles_1d.psi",
        "equilibrium.time_slice.{i}.profiles_1d.q",
        "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
        "equilibrium.time_slice.{i}.boundary.outline.r",
        "equilibrium.time_slice.{i}.boundary.outline.z",
        "core_profiles.time",
        "core_profiles.profiles_1d.{i}.time",
        f"core_profiles.profiles_1d.{{i}}.electrons.{quantity}",
        "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
        *_WALL_LIMITER_READS,
    )


def _mhd_linear_profile_reads(field: str) -> tuple[str, ...]:
    base = "mhd_linear.time_slice.{i}.toroidal_mode.{j}"
    return (
        "mhd_linear.time", "mhd_linear.code.parameters",
        f"{base}.n_tor", f"{base}.energy_perturbed", f"{base}.m_pol_dominant",
        f"{base}.plasma.grid.dim1", f"{base}.plasma.grid.dim2",
        f"{base}.plasma.{field}.real", f"{base}.plasma.{field}.imaginary",
    )


#: What the equilibrium helpers (as_equilibrium, the psi-convention probe, the
#: derived-profile updaters) read off a slice beside the constraints.
_EQUILIBRIUM_SLICE_READS = (
    "equilibrium.code.parameters", "equilibrium.ids_properties.cocos",
    "equilibrium.ids_properties.comment", "equilibrium.ids_properties.homogeneous_time",
    "equilibrium.time", "equilibrium.time_slice.{i}.time",
    "equilibrium.vacuum_toroidal_field.b0", "equilibrium.vacuum_toroidal_field.r0",
    "equilibrium.time_slice.{i}.boundary.outline.r", "equilibrium.time_slice.{i}.boundary.outline.z",
    "equilibrium.time_slice.{i}.global_quantities.ip",
    "equilibrium.time_slice.{i}.global_quantities.b0",
    "equilibrium.time_slice.{i}.global_quantities.major_radius",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.b_field_tor",
    "equilibrium.time_slice.{i}.global_quantities.psi_axis",
    "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
    "equilibrium.time_slice.{i}.global_quantities.q_axis",
    "equilibrium.time_slice.{i}.global_quantities.q_95",
    "equilibrium.time_slice.{i}.global_quantities.q_min.value",
    "equilibrium.time_slice.{i}.global_quantities.q_min.rho_tor_norm",
    "equilibrium.time_slice.{i}.profiles_1d.psi", "equilibrium.time_slice.{i}.profiles_1d.psi_norm",
    "equilibrium.time_slice.{i}.profiles_1d.phi", "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
    "equilibrium.time_slice.{i}.profiles_1d.q", "equilibrium.time_slice.{i}.profiles_1d.f",
    "equilibrium.time_slice.{i}.profiles_1d.pressure",
    "equilibrium.time_slice.{i}.profiles_1d.dpressure_dpsi", "equilibrium.time_slice.{i}.profiles_1d.f_df_dpsi",
    "equilibrium.time_slice.{i}.profiles_1d.area", "equilibrium.time_slice.{i}.profiles_1d.volume",
    "equilibrium.time_slice.{i}.profiles_1d.r_inboard", "equilibrium.time_slice.{i}.profiles_1d.r_outboard",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid_type.index",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1", "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
    "equilibrium.time_slice.{i}.profiles_2d.0.psi", "equilibrium.time_slice.{i}.profiles_2d.0.j_tor",
)

#: What vaft.omas.efit_quality.efit_quality_metrics reads beside the constraints.
_EFIT_QUALITY_READS = (
    *_EFIT_CONSTRAINT_READS,
    "equilibrium.time_slice.{i}.global_quantities.ip",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z",
    "equilibrium.time_slice.{i}.global_quantities.psi_axis",
    "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
    "equilibrium.time_slice.{i}.profiles_2d.0.psi",
)

#: What vaft.validation.equilibrium.verify_convergence reads for one slice:
#: EFIT's a-file verdict and tolerances inside code.parameters, the stored
#: Grad-Shafranov deviation, the run flag and the declared result, plus what
#: convergence_metrics' self-consistency block reads (the I_p constraint and
#: the psi map at the axis and boundary) whether or not the verdict uses it.
_CONVERGENCE_VERDICT_READS = (
    "equilibrium.code.parameters",
    "equilibrium.code.output_flag",
    "equilibrium.time_slice.{i}.convergence.iterations_n",
    "equilibrium.time_slice.{i}.convergence.grad_shafranov_deviation_value",
    "equilibrium.time_slice.{i}.convergence.result.name",
    "equilibrium.time_slice.{i}.convergence.result.index",
    "equilibrium.time_slice.{i}.convergence.result.description",
    *(f"equilibrium.time_slice.{{i}}.constraints.ip.{leaf}"
      for leaf in ("measured", "measured_error_upper", "reconstructed", "chi_squared")),
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z",
    "equilibrium.time_slice.{i}.global_quantities.psi_axis",
    "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
    "equilibrium.time_slice.{i}.profiles_2d.0.psi",
)

#: current_overview_reconstruction: measured I_p, the reconstructed I_p of
#: every slice with its convergence verdict, PF coil currents and eddy currents.
_CURRENT_OVERVIEW_RECONSTRUCTION_READS = (
    "magnetics.ip.0.data", "magnetics.ip.0.time", *_MAGNETICS_TIME,
    "equilibrium.time", "equilibrium.time_slice.{i}.time",
    "equilibrium.time_slice.{i}.global_quantities.ip",
    *_CONVERGENCE_VERDICT_READS,
    "pf_active.time", "pf_active.coil.{i}.current.data", "pf_active.coil.{i}.current.time",
    "pf_active.coil.{i}.name",
    "pf_passive.time", "pf_passive.loop.{i}.current",
    "dataset_description.data_entry.pulse",
)

RECIPES: dict[str, Any] = {
    # --- magnetics -----------------------------------------------------------
    "plasma_current_time": LineRecipe(
        y_path="magnetics.ip.0.data",
        x_paths=("magnetics.ip.0.time",) + _MAGNETICS_TIME,
        y_label="Plasma Current",
        y_unit="A",
        title="Plasma Current",
        orientation="intuitive",
    ),
    "diamagnetic_flux_time": LineRecipe(
        y_path="magnetics.diamagnetic_flux.0.data",
        x_paths=("magnetics.diamagnetic_flux.0.time",) + _MAGNETICS_TIME,
        y_label="Diamagnetic Flux",
        y_unit="Wb",
        title="Diamagnetic Flux",
        orientation="intuitive",
    ),
    "flux_loop_time_flux": LineRecipe(
        y_path="magnetics.flux_loop.{i}.flux.data",
        index="channel",
        x_paths=(
            "magnetics.flux_loop.{i}.flux.time",
            "magnetics.flux_loop.time",
            "magnetics.time",
        ),
        y_label="Poloidal Flux",
        y_unit="Wb",
        label_path="magnetics.flux_loop.{i}.name",
        title="Flux Loop Flux",
    ),
    "flux_loop_time_voltage": LineRecipe(
        y_path="magnetics.flux_loop.{i}.voltage.data",
        index="channel",
        x_paths=(
            "magnetics.flux_loop.{i}.voltage.time",
            "magnetics.flux_loop.time",
            "magnetics.time",
        ),
        y_label="Loop Voltage",
        y_unit="V",
        label_path="magnetics.flux_loop.{i}.name",
        title="Flux Loop Voltage",
    ),
    "flux_loop_spatial_flux": ChannelProfileRecipe(
        y_path="magnetics.flux_loop.{i}.flux.data",
        time_paths=("magnetics.flux_loop.{i}.flux.time", "magnetics.flux_loop.time", "magnetics.time"),
        y_label="Poloidal Flux",
        y_unit="Wb",
        label_path="magnetics.flux_loop.{i}.name",
        title="Flux loops",
    ),
    "b_field_probe_spatial_field": ChannelProfileRecipe(
        y_path="magnetics.b_field_pol_probe.{i}.field.data",
        time_paths=("magnetics.b_field_pol_probe.{i}.field.time", "magnetics.b_field_pol_probe.time", "magnetics.time"),
        y_label="Poloidal Field",
        y_unit="T",
        label_path="magnetics.b_field_pol_probe.{i}.name",
        title="B-field probes",
    ),
    "b_field_probe_time_field": LineRecipe(
        y_path="magnetics.b_field_pol_probe.{i}.field.data",
        index="channel",
        x_paths=(
            "magnetics.b_field_pol_probe.{i}.field.time",
            "magnetics.b_field_pol_probe.time",
            "magnetics.time",
        ),
        y_label="Poloidal Field",
        y_unit="T",
        label_path="magnetics.b_field_pol_probe.{i}.name",
        title="B-field Probes",
    ),
    "mirnov_time_voltage": LineRecipe(
        y_path="magnetics.b_field_pol_probe.{i}.voltage.data",
        index="channel",
        x_paths=("magnetics.b_field_pol_probe.{i}.voltage.time", "magnetics.time"),
        y_label="Mirnov Signal",
        y_unit="V",
        label_path="magnetics.b_field_pol_probe.{i}.name",
        title="Mirnov Coils",
    ),
    # --- pf_active -----------------------------------------------------------
    "pf_coil_time_current": LineRecipe(
        y_path="pf_active.coil.{i}.current.data",
        index="channel",
        x_paths=("pf_active.coil.{i}.current.time", "pf_active.time"),
        y_label="Coil Current",
        y_unit="A",
        label_path="pf_active.coil.{i}.name",
        title="PF Coil Currents",
    ),
    "pf_coil_time_current_turns": LineRecipe(
        y_path="pf_active.coil.{i}.current.data",
        index="channel",
        x_paths=("pf_active.coil.{i}.current.time", "pf_active.time"),
        y_label="Coil Ampere-turns",
        y_unit="A-turns",
        label_path="pf_active.coil.{i}.name",
        weight_path="pf_active.coil.{i}.element.:.turns_with_sign",
        title="PF Coil Ampere-turns",
    ),
    # --- equilibrium global quantities ---------------------------------------
    "equilibrium_time_plasma_current": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.ip",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Plasma Current",
        y_unit="A",
        title="Equilibrium Plasma Current",
        orientation="intuitive",
    ),
    "equilibrium_time_li": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.li_3",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Internal Inductance li_3",
        title="Internal Inductance",
    ),
    "equilibrium_time_beta_p": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.beta_pol",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Poloidal Beta",
        title="Poloidal Beta",
    ),
    "equilibrium_time_beta_t": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.beta_tor",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Toroidal Beta",
        title="Toroidal Beta",
    ),
    "equilibrium_time_beta_n": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.beta_normal",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Normalized Beta",
        title="Normalized Beta",
    ),
    "equilibrium_time_w_mhd": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.energy_mhd",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="MHD Stored Energy",
        y_unit="J",
        title="MHD Stored Energy",
    ),
    "equilibrium_time_w_mag": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.energy_mag",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Magnetic Stored Energy",
        y_unit="J",
        title="Magnetic Stored Energy",
    ),
    "equilibrium_time_w_tot": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.energy_total",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Total Stored Energy",
        y_unit="J",
        title="Total Stored Energy",
    ),
    "equilibrium_time_q0": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.q_axis",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="q on axis",
        title="q0",
    ),
    "equilibrium_time_q95": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.q_95",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="q95",
        title="q95",
    ),
    "equilibrium_time_qa": LineRecipe(
        y_path="equilibrium.time_slice.{i}.global_quantities.qa",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="qa",
        title="qa",
    ),
    "equilibrium_time_major_radius": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.geometric_axis.r",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Major Radius",
        y_unit="m",
        title="Equilibrium Major Radius",
    ),
    # Boundary shape: the IDS boundary leaves, which an EFIT
    # export does not store and vaft.omas.update_equilibrium_derived_profiles
    # (through update_equilibrium_boundary) fills from the LCFS.
    "equilibrium_time_minor_radius": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.minor_radius",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Minor Radius a",
        y_unit="m",
        title="Minor Radius",
    ),
    "equilibrium_time_elongation": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.elongation",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Elongation κ",
        title="Boundary Elongation",
    ),
    "equilibrium_time_triangularity": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.triangularity",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Triangularity δ",
        title="Boundary Triangularity (mean of upper and lower)",
    ),
    "equilibrium_time_triangularity_upper": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.triangularity_upper",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Upper Triangularity δ_u",
        title="Upper Triangularity",
    ),
    "equilibrium_time_triangularity_lower": LineRecipe(
        y_path="equilibrium.time_slice.{i}.boundary.triangularity_lower",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Lower Triangularity δ_l",
        title="Lower Triangularity",
    ),
    "equilibrium_time_diamagnetic_flux": LineRecipe(
        y_path="equilibrium.time_slice.{i}.constraints.diamagnetic_flux.measured",
        index="time_slice",
        x_paths=_EQ_TIME,
        y_label="Diamagnetic Flux",
        y_unit="Wb",
        title="Diamagnetic Flux Constraint",
    ),
    # --- tf ------------------------------------------------------------------
    "tf_coil_time_b_t": LineRecipe(
        y_path="tf.b_field_tor_vacuum_r.data",
        x_paths=("tf.b_field_tor_vacuum_r.time", "tf.time"),
        y_label="Toroidal Field",
        y_unit="T",
        title="Toroidal Field",
        # tf.b_field_tor_vacuum_r.data is B_t * R [T*m]; divide by the reference
        # radius to recover the field itself, matching the legacy renderer.
        divide_by_path="tf.r0",
        orientation="intuitive",
    ),
    "tf_coil_time_b_t_vacuum_r": LineRecipe(
        y_path="tf.b_field_tor_vacuum_r.data",
        x_paths=("tf.b_field_tor_vacuum_r.time", "tf.time"),
        y_label="B_t * R",
        y_unit="T m",
        title="Vacuum B_t * R",
        orientation="intuitive",
    ),
    "tf_coil_time_current": LineRecipe(
        y_path="tf.coil.{i}.current.data",
        index="channel",
        x_paths=("tf.coil.{i}.current.time", "tf.time"),
        y_label="TF Coil Current",
        y_unit="A",
        label_path="tf.coil.{i}.name",
        title="TF Coil Current",
    ),
    # --- other diagnostics ---------------------------------------------------
    "spectrometer_uv_time_intensity": LineRecipe(
        y_path="spectrometer_uv.channel.{i}.processed_line.0.intensity.data",
        index="channel",
        x_paths=("spectrometer_uv.time",),
        y_label="Line Intensity",
        y_unit="a.u.",
        label_path="spectrometer_uv.channel.{i}.name",
        title="UV Line Intensity",
    ),
    # Net launched ECH power, forward minus reflected; noisy and
    # spiky, so the plot is usually read with smooth=.
    "ec_launchers_time_power": LineRecipe(
        y_path="ec_launchers.beam.{i}.power_launched.data",
        index="channel",
        x_paths=("ec_launchers.beam.{i}.power_launched.time", "ec_launchers.time"),
        y_label="Launched Power",
        y_unit="W",
        label_path="ec_launchers.beam.{i}.name",
        title="EC Launched Power",
    ),
    "nbi_time_energy": LineRecipe(
        y_path="nbi.unit.{i}.energy.data",
        index="channel",
        x_paths=("nbi.unit.{i}.energy.time", "nbi.time"),
        y_label="Full beam energy",
        y_unit="eV",
        label_path="nbi.unit.{i}.name",
        title="NBI Full Beam Energy",
    ),
    "nbi_time_scope": CallableRecipe(
        builder=_build_nbi_scope, reads=_NBI_SCOPE_READS, backend=NEUTRAL,
        available=_nbi_scope_available, multi_entry=True, windowed=True,
        choices={
            "field": ChoiceDeclaration("extracted_power", tuple(_NBI_SCOPE_FIELDS)),
            "time_reference": ChoiceDeclaration(None, ("nominal", "archive")),
        },
    ),
    "nbi_time_daq": CallableRecipe(
        builder=_build_nbi_daq, reads=_NBI_DAQ_READS, backend=NEUTRAL,
        available=_nbi_daq_available, multi_entry=True, windowed=True,
    ),
    "rogowski_coil_time_current": LineRecipe(
        y_path="magnetics.rogowski_coil.{i}.current.data",
        index="channel",
        x_paths=("magnetics.rogowski_coil.{i}.current.time", "magnetics.time"),
        y_label="Rogowski Current",
        y_unit="A",
        label_path="magnetics.rogowski_coil.{i}.name",
        title="Rogowski Coil Current",
    ),
    "barometry_time_pressure": LineRecipe(
        y_path="barometry.gauge.{i}.pressure.data",
        index="channel",
        x_paths=("barometry.gauge.{i}.pressure.time",),
        y_label="Neutral Pressure",
        y_unit="Pa",
        label_path="barometry.gauge.{i}.name",
        title="Neutral Pressure",
    ),
    "soft_x_rays_time_power": LineRecipe(
        # VEST maps SXR digitizer traces to ``brightness`` (what IMAS defines for
        # a detector signal); ``power`` is kept for externally sourced ODS.
        y_path="soft_x_rays.channel.{i}.brightness.data",
        fallback_y_paths=("soft_x_rays.channel.{i}.power.data",),
        index="channel",
        x_paths=(
            "soft_x_rays.channel.{i}.brightness.time",
            "soft_x_rays.channel.{i}.power.time",
            "soft_x_rays.time",
        ),
        y_label="Soft X-ray Signal",
        y_unit="a.u.",
        label_path="soft_x_rays.channel.{i}.name",
        title="Soft X-ray Signals",
    ),
    "interferometer_time_n_e_line": LineRecipe(
        y_path="interferometer.channel.{i}.n_e_line.data", index="channel",
        x_paths=("interferometer.channel.{i}.n_e_line.time", "interferometer.time"),
        y_label="Line-integrated Electron Density", y_unit="m^-2",
        label_path="interferometer.channel.{i}.name", title="Interferometer Line Density",
    ),
    "thomson_scattering_time_electron_temperature": LineRecipe(
        y_path="thomson_scattering.channel.{i}.t_e.data",
        index="channel",
        x_paths=("thomson_scattering.channel.{i}.t_e.time", "thomson_scattering.time"),
        y_label="Electron Temperature",
        y_unit="eV",
        label_path="thomson_scattering.channel.{i}.name",
        title="Thomson T_e",
    ),
    "thomson_scattering_time_electron_density": LineRecipe(
        y_path="thomson_scattering.channel.{i}.n_e.data",
        index="channel",
        x_paths=("thomson_scattering.channel.{i}.n_e.time", "thomson_scattering.time"),
        y_label="Electron Density",
        y_unit="m^-3",
        label_path="thomson_scattering.channel.{i}.name",
        title="Thomson n_e",
    ),
    "charge_exchange_time_ion_temperature": LineRecipe(
        y_path="charge_exchange.channel.{i}.ion.0.t_i.data",
        index="channel",
        x_paths=("charge_exchange.channel.{i}.ion.0.t_i.time", "charge_exchange.time"),
        y_label="Ion Temperature",
        y_unit="eV",
        label_path="charge_exchange.channel.{i}.name",
        title="CES T_i",
    ),
    "charge_exchange_time_velocity_tor": LineRecipe(
        y_path="charge_exchange.channel.{i}.ion.0.velocity_tor.data",
        index="channel",
        x_paths=(
            "charge_exchange.channel.{i}.ion.0.velocity_tor.time",
            "charge_exchange.time",
        ),
        y_label="Toroidal Rotation",
        y_unit="m/s",
        label_path="charge_exchange.channel.{i}.name",
        title="CES v_tor",
    ),
    "electron_temperature_time": LineRecipe(
        y_path="core_profiles.profiles_1d.{i}.electrons.temperature",
        index="time_slice_mean",
        x_paths=("core_profiles.time",),
        y_label="<T_e>",
        y_unit="eV",
        title="Volume-averaged T_e",
    ),
    "electron_density_time": LineRecipe(
        y_path="core_profiles.profiles_1d.{i}.electrons.density",
        index="time_slice_mean",
        x_paths=("core_profiles.time",),
        y_label="<n_e>",
        y_unit="m^-3",
        title="Volume-averaged n_e",
    ),
    # --- 1D profiles ---------------------------------------------------------
    "nbi_profile_electron_heating": CallableRecipe(
        builder=_nbi_profile_builder(
            field="electrons.energy",
            y_label="NBI electron heating",
            y_unit="W.m^-3",
            heading="NBI electron heating",
        ),
        description="Beam power density to electrons, from a mapped NUBEAM result.",
        reads=_nbi_reads("electrons.energy"),
        backend=NEUTRAL,
    ),
    "nbi_profile_ion_heating": CallableRecipe(
        builder=_nbi_profile_builder(
            field="total_ion_energy",
            y_label="NBI ion heating",
            y_unit="W.m^-3",
            heading="NBI ion heating",
        ),
        description="Beam power density to ions, from a mapped NUBEAM result.",
        reads=_nbi_reads("total_ion_energy"),
        backend=NEUTRAL,
    ),
    "nbi_profile_current_drive": CallableRecipe(
        builder=_nbi_profile_builder(
            field="j_parallel",
            y_label="NBI driven current density",
            y_unit="A.m^-2",
            heading="NBI driven current",
        ),
        description="Beam-driven parallel current density, from a mapped NUBEAM result.",
        reads=_nbi_reads("j_parallel"),
        backend=NEUTRAL,
    ),
    "equilibrium_profile_pressure": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.pressure",
        y_label="Pressure",
        y_unit="Pa",
    ),
    "equilibrium_profile_q": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.q",
        y_label="Safety Factor q",
        # q carries the sign of the source's COCOS -- sgn(Ip)*sgn(B0) in the
        # 11-family -- so half the machines in a cross-machine overlay store it
        # negative.  Draw it the way it is read, per entry; f, ffprime and
        # pprime stay canonical because their sign also carries gradient
        # direction, and can be flipped with orientation="intuitive".
        orientation="intuitive",
    ),
    "equilibrium_profile_j_tor": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.j_tor",
        y_label="Toroidal Current Density",
        y_unit="A/m^2",
    ),
    "equilibrium_profile_pprime": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.dpressure_dpsi",
        fallback_y_paths=("equilibrium.time_slice.{i}.profiles_1d.pprime",),
        y_label="dp/dpsi",
        y_unit="Pa/Wb",
    ),
    "equilibrium_profile_f": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.f",
        y_label="F = R B_t",
        y_unit="T m",
    ),
    "equilibrium_profile_ffprime": ProfileRecipe(
        y_path="equilibrium.time_slice.{i}.profiles_1d.f_df_dpsi",
        fallback_y_paths=("equilibrium.time_slice.{i}.profiles_1d.ffprime",),
        y_label="F dF/dpsi",
        y_unit="T^2 m^2/Wb",
    ),
    "electron_temperature_profile": ProfileRecipe(
        y_path="core_profiles.profiles_1d.{i}.electrons.temperature",
        coordinate_paths={
            "rho_tor_norm": "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
            "psi_norm": "core_profiles.profiles_1d.{i}.grid.rho_pol_norm",
        },
        # grid.rho_pol_norm is sqrt(psi_N): drawn squared under the psi_N label.
        coordinate_forms={"psi_norm": "square"},
        slice_container="core_profiles.profiles_1d",
        y_label="Electron Temperature",
        y_unit="eV",
    ),
    "electron_density_profile": ProfileRecipe(
        y_path="core_profiles.profiles_1d.{i}.electrons.density",
        coordinate_paths={
            "rho_tor_norm": "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
            "psi_norm": "core_profiles.profiles_1d.{i}.grid.rho_pol_norm",
        },
        # grid.rho_pol_norm is sqrt(psi_N): drawn squared under the psi_N label.
        coordinate_forms={"psi_norm": "square"},
        slice_container="core_profiles.profiles_1d",
        y_label="Electron Density",
        y_unit="m^-3",
    ),
    "ion_temperature_profile": ProfileRecipe(
        y_path="core_profiles.profiles_1d.{i}.ion.0.temperature",
        coordinate_paths={
            "rho_tor_norm": "core_profiles.profiles_1d.{i}.grid.rho_tor_norm"
        },
        slice_container="core_profiles.profiles_1d",
        y_label="Ion Temperature",
        y_unit="eV",
    ),
    "thermal_pressure_profile": ProfileRecipe(
        y_path="core_profiles.profiles_1d.{i}.pressure_thermal",
        coordinate_paths={
            "rho_tor_norm": "core_profiles.profiles_1d.{i}.grid.rho_tor_norm"
        },
        slice_container="core_profiles.profiles_1d",
        y_label="Thermal Pressure",
        y_unit="Pa",
    ),
    "thomson_scattering_profile_electron_temperature": ProfileRecipe(
        y_path="thomson_scattering.channel.{i}.t_e.data",
        index="channel",
        coordinate_paths={"r_major": "thomson_scattering.channel.{i}.position.r"},
        default_coordinate="r_major",
        slice_container="thomson_scattering.channel",
        y_label="Electron Temperature",
        y_unit="eV",
    ),
    "thomson_scattering_profile_electron_density": ProfileRecipe(
        y_path="thomson_scattering.channel.{i}.n_e.data",
        index="channel",
        coordinate_paths={"r_major": "thomson_scattering.channel.{i}.position.r"},
        default_coordinate="r_major",
        slice_container="thomson_scattering.channel",
        y_label="Electron Density",
        y_unit="m^-3",
    ),
    "charge_exchange_profile_ion_temperature": ProfileRecipe(
        y_path="charge_exchange.channel.{i}.ion.0.t_i.data",
        index="channel",
        coordinate_paths={"r_major": "charge_exchange.channel.{i}.position.r.data"},
        default_coordinate="r_major",
        slice_container="charge_exchange.channel",
        y_label="Ion Temperature",
        y_unit="eV",
    ),
    "charge_exchange_profile_velocity_tor": ProfileRecipe(
        y_path="charge_exchange.channel.{i}.ion.0.velocity_tor.data",
        index="channel",
        coordinate_paths={"r_major": "charge_exchange.channel.{i}.position.r.data"},
        default_coordinate="r_major",
        slice_container="charge_exchange.channel",
        y_label="Toroidal Rotation",
        y_unit="m/s",
    ),
    # --- 2D fields -----------------------------------------------------------
    "equilibrium_field_psi": FieldRecipe(
        r_path="equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
        z_path="equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
        value_path="equilibrium.time_slice.{i}.profiles_2d.0.psi",
        value_label="Poloidal Flux [Wb]",
        boundary_paths=(
            "equilibrium.time_slice.{i}.boundary.outline.r",
            "equilibrium.time_slice.{i}.boundary.outline.z",
        ),
        title="Poloidal Flux",
        # OMAS equilibrium profiles_2d uses (dim1=R, dim2=Z).  Field2D and
        # Matplotlib consume (Z, R); square EFIT grids previously concealed
        # this transpose because their shapes are identical.
        values_order="rz",
        fields=("psi",),
    ),
    "equilibrium_field_2d": FieldRecipe(
        r_path="equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
        z_path="equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
        # psi is what every field needs -- the others are read from it or
        # from the profiles it indexes -- so availability is psi's.
        value_path="equilibrium.time_slice.{i}.profiles_2d.0.psi",
        value_label="Poloidal Flux [Wb]",
        boundary_paths=(
            "equilibrium.time_slice.{i}.boundary.outline.r",
            "equilibrium.time_slice.{i}.boundary.outline.z",
        ),
        title="Equilibrium 2-D Field",
        values_order="rz",
        fields=EQUILIBRIUM_FIELD_NAMES,
    ),
    # --- geometry ------------------------------------------------------------
    "wall_geometry_poloidal": GeometryRecipe(
        layers=(
            (
                "polygon",
                "wall.description_2d.0.limiter.unit.{i}.outline.r",
                "wall.description_2d.0.limiter.unit.{i}.outline.z",
                "wall.description_2d.0.limiter.unit",
                "",
                {"color": "feature:wall"},
            ),
        ),
        title="First Wall",
    ),
    "magnetics_geometry_poloidal": GeometryRecipe(
        layers=(
            (
                "points",
                "magnetics.flux_loop.{i}.position.0.r",
                "magnetics.flux_loop.{i}.position.0.z",
                "magnetics.flux_loop",
                "Flux Loops",
                {"marker": "s", "markersize": 3, "color": palette(0)},
            ),
            (
                "points",
                "magnetics.b_field_pol_probe.{i}.position.r",
                "magnetics.b_field_pol_probe.{i}.position.z",
                "magnetics.b_field_pol_probe",
                "B-field Probes",
                {"marker": "x", "markersize": 4, "color": palette(1)},
            ),
        ),
        title="Magnetic Diagnostics",
        annotate_indices=True,
    ),
    "equilibrium_geometry_boundary": GeometryRecipe(
        layers=(
            (
                "polygon",
                "equilibrium.time_slice.{i}.boundary.outline.r",
                "equilibrium.time_slice.{i}.boundary.outline.z",
                "equilibrium.time_slice",
                "",
                {"color": "feature:boundary"},
            ),
        ),
        title="Plasma Boundary",
        role=EQUILIBRIUM_ROLE,
    ),
    "thomson_scattering_geometry_poloidal": GeometryRecipe(
        layers=(
            (
                "points",
                "thomson_scattering.channel.{i}.position.r",
                "thomson_scattering.channel.{i}.position.z",
                "thomson_scattering.channel",
                "",
                {"marker": "o", "markersize": 3},
            ),
        ),
        title="Thomson Scattering Positions",
    ),
    "charge_exchange_geometry_poloidal": GeometryRecipe(
        layers=(
            (
                "points",
                "charge_exchange.channel.{i}.position.r.data",
                "charge_exchange.channel.{i}.position.z.data",
                "charge_exchange.channel",
                "",
                {"marker": "d", "markersize": 3},
            ),
        ),
        title="Charge-exchange Positions",
    ),
    # --- spectrograms --------------------------------------------------------
    "mirnov_spectrogram": SpectrogramRecipe(
        signal_path="magnetics.b_field_pol_probe.{i}.voltage.data",
        time_paths=("magnetics.b_field_pol_probe.{i}.voltage.time", "magnetics.time"),
        container="magnetics.b_field_pol_probe",
        label_path="magnetics.b_field_pol_probe.{i}.name",
    ),
    "soft_x_rays_spectrogram": SpectrogramRecipe(
        signal_path="soft_x_rays.channel.{i}.brightness.data",
        fallback_signal_paths=("soft_x_rays.channel.{i}.power.data",),
        time_paths=(
            "soft_x_rays.channel.{i}.brightness.time",
            "soft_x_rays.channel.{i}.power.time",
            "soft_x_rays.time",
        ),
        container="soft_x_rays.channel",
        label_path="soft_x_rays.channel.{i}.name",
    ),
    "interferometer_spectrogram": CallableRecipe(
        builder=lambda ods, **options: _build_interferometer_spectrogram(ods, **options),
        description="Time-frequency map of one interferometer channel's density fluctuation.",
        reads=("interferometer.channel.{i}.n_e_line.data", "interferometer.channel.{i}.n_e_line.time", "interferometer.time", "interferometer.channel.{i}.name"),
        backend=NEUTRAL,
    ),
    # --- power spectra -------------------------------------------------------
    "mirnov_spectrum": PowerSpectrumRecipe(
        signal_path="magnetics.b_field_pol_probe.{i}.voltage.data",
        time_paths=("magnetics.b_field_pol_probe.{i}.voltage.time", "magnetics.time"),
        container="magnetics.b_field_pol_probe",
        label_path="magnetics.b_field_pol_probe.{i}.name",
        value_label="PSD [V^2/Hz]",
    ),
    "soft_x_rays_spectrum": PowerSpectrumRecipe(
        signal_path="soft_x_rays.channel.{i}.brightness.data",
        fallback_signal_paths=("soft_x_rays.channel.{i}.power.data",),
        time_paths=(
            "soft_x_rays.channel.{i}.brightness.time",
            "soft_x_rays.channel.{i}.power.time",
            "soft_x_rays.time",
        ),
        container="soft_x_rays.channel",
        label_path="soft_x_rays.channel.{i}.name",
    ),
    "interferometer_spectrum": PowerSpectrumRecipe(
        signal_path="interferometer.channel.{i}.n_e_line.data",
        time_paths=("interferometer.channel.{i}.n_e_line.time", "interferometer.time"),
        container="interferometer.channel",
        label_path="interferometer.channel.{i}.name",
    ),
    # --- composites ----------------------------------------------------------
    "summary_time_energy": PanelRecipe(
        members=(
            "equilibrium_time_w_mhd",
            "equilibrium_time_w_mag",
            "equilibrium_time_w_tot",
        ),
        suptitle="Stored Energy",
    ),
    "equilibrium_time_beta": PanelRecipe(
        members=(
            "equilibrium_time_beta_p",
            "equilibrium_time_beta_t",
            "equilibrium_time_beta_n",
        ),
        suptitle="Beta",
    ),
    "summary_time_voltage_consumption": PanelRecipe(
        members=("plasma_current_time", "flux_loop_time_voltage"),
        suptitle="Voltage Consumption",
    ),
    "equilibrium_time_shape": PanelRecipe(
        members=(
            "equilibrium_time_major_radius",
            "equilibrium_time_minor_radius",
            "equilibrium_time_elongation",
            "equilibrium_time_triangularity_upper",
            "equilibrium_time_triangularity_lower",
        ),
        ncols=1,
        suptitle="Boundary Shape",
    ),
    "equilibrium_time_virial": PanelRecipe(
        members=(
            "equilibrium_time_beta_p",
            "equilibrium_time_li",
            "equilibrium_time_w_mhd",
        ),
        suptitle="Virial Equilibrium Quantities",
    ),
    "passive_structure_time_current": CallableRecipe(
        builder=lambda ods, **options: _build_passive_current(ods, **options),
        description="Eddy current in the passive structure, summed over loops.",
        reads=("pf_passive.time", "pf_passive.loop.{i}.current", "pf_passive.loop.{i}.name", "pf_passive.loop.{i}.identifier"),
        backend=NEUTRAL,
    ),
    "current_overview": PanelRecipe(
        members=(
            "plasma_current_time",
            "pf_coil_time_current",
            "passive_structure_time_current",
        ),
        suptitle="Electromagnetic Currents",
    ),
    # The slide companion of current_overview: the reconstructed I_p of every
    # slice beside the measurement, the PF coil currents and the eddy total
    # over its loops, all in kA (built by code, so the scaling is the builder's).
    "current_overview_reconstruction": CallableRecipe(
        builder=lambda ods, **options: _build_current_overview_reconstruction(ods, **options),
        description="Measured and reconstructed I_p, PF coil currents and eddy currents, in kA.",
        reads=_CURRENT_OVERVIEW_RECONSTRUCTION_READS,
        backend=NEUTRAL,
        windowed=True,
    ),
    "core_profiles_time_volume_averaged": PanelRecipe(
        members=(
            "electron_temperature_time",
            "electron_density_time",
        ),
        suptitle="Volume-averaged Core Profiles",
    ),
    "spectrometer_uv_time_impurity": PanelRecipe(
        members=("plasma_current_time", "spectrometer_uv_time_intensity"),
        suptitle="Impurity Line Intensity",
    ),
    "magnetics_overview": PanelRecipe(
        members=(
            "plasma_current_time",
            "pf_coil_time_current",
            "flux_loop_time_flux",
            "b_field_probe_time_field",
        ),
        ncols=2,
        share_x=False,
        suptitle="Shot Diagnostics Overview",
    ),
    "equilibrium_overview_histories": PanelRecipe(
        members=(
            "equilibrium_time_plasma_current",
            "equilibrium_time_beta_p",
            "equilibrium_time_li",
            "equilibrium_time_q95",
        ),
        ncols=2,
        share_x=False,
        suptitle="Equilibrium Time Histories",
    ),
    "equilibrium_overview_profiles": PanelRecipe(
        members=(
            "equilibrium_profile_pressure",
            "equilibrium_profile_j_tor",
            "equilibrium_profile_q",
        ),
        ncols=3,
        share_x=True,
        suptitle="Equilibrium Profiles",
    ),
    "impa_time_field": CallableRecipe(
        builder=lambda ods, **options: _build_impa_lines(ods, quantity="field", **options),
        description="Compensated internal Bz from the IMPA Hall-probe array.",
        reads=_impa_reads("field"),
        backend=NEUTRAL,
    ),
    "impa_time_voltage": CallableRecipe(
        builder=lambda ods, **options: _build_impa_lines(ods, quantity="voltage", **options),
        description="Raw IMPA Hall-probe voltages.",
        reads=_impa_reads("voltage"),
        backend=NEUTRAL,
    ),
    "impa_profile_field": CallableRecipe(
        builder=lambda ods, **options: _build_impa_tf_profile(ods, **options),
        description="IMPA measured field against probe radius with the 1/R model.",
        reads=(*_impa_reads("field", "voltage"), "magnetics.b_field_tor_probe.{i}.position.r", "magnetics.b_field_pol_probe.{i}.position.r", "tf.coil.0.current.data", "tf.time"),
        backend=NEUTRAL,
    ),
    "impa_overview": PanelRecipe(
        members=("impa_time_voltage", "impa_time_field",
                 "impa_profile_field", "tf_coil_time_current"),
        ncols=2, share_x=False, suptitle="IMPA Validation Overview",
    ),
    "soft_x_rays_overview": PanelRecipe(
        members=("soft_x_rays_time_power", "soft_x_rays_geometry_lines_of_sight"),
        share_x=False,
        suptitle="Soft X-ray Overview",
    ),
    "diagnostics_overview": PanelRecipe(
        members=(
            "flux_loop_time_flux",
            "b_field_probe_time_field",
            "mirnov_time_voltage",
            "impa_time_field",
            "soft_x_rays_time_power",
            "interferometer_time_n_e_line",
            "thomson_scattering_time_electron_density",
            "charge_exchange_time_ion_temperature",
            "spectrometer_uv_time_intensity",
            "barometry_time_pressure",
        ),
        ncols=2,
        share_x=False,
        suptitle="Diagnostics Overview",
        # An overview compares the trustworthy signals; flagged channels would
        # only obscure them, so they are excluded here and only here.
        member_defaults={"validity": "mask"},
    ),
    "interferometer_overview": PanelRecipe(
        members=("interferometer_time_n_e_line", "interferometer_spectrogram"),
        suptitle="Interferometer Overview",
    ),
}


# ---------------------------------------------------------------------------
# Builders for the plots that need computation rather than a plain path read
# ---------------------------------------------------------------------------


def _build_interferometer_spectrogram(ods: Any, *, channel: int = 0, **options: Any) -> Spectrogram:
    """Time-frequency map of one interferometer channel's density *fluctuation*.

    ``n_e_line`` is a line-integrated density, not an AC-coupled signal like a
    Mirnov voltage: its quasi-DC trend (up to ~1e19 m^-2) dwarfs any kHz-scale
    fluctuation, so a spectrogram of the raw trace is dominated by the ~0 Hz
    bin and shows nothing else. This high-pass filters the trend out first.
    The default window/step also adapt to the actual sample rate rather than
    assuming the ~250 kHz Mirnov default, since interferometer MAT files can
    be sampled far faster.
    """
    from vaft.process.signal_processing import butterworth_highpass

    index = int(channel)
    signal_values = _array(ods, f"interferometer.channel.{index}.n_e_line.data")
    if signal_values is None:
        raise ValueError(f"interferometer.channel.{index}.n_e_line.data is not available")
    time = _first_time(
        ods,
        (f"interferometer.channel.{index}.n_e_line.time", "interferometer.time"),
    )
    if time is None or time.size != signal_values.size:
        time = _untimed_axis(
            signal_values.size, options, f"interferometer.channel.{index}.n_e_line.data"
        )

    sample_rate = options.get("sample_rate")
    if sample_rate is None:
        steps = np.diff(time)
        positive = steps[steps > 0]
        if not positive.size:
            raise ValueError(
                f"interferometer.channel.{index} has no increasing time samples to "
                "derive a sample rate from; pass sample_rate= in Hz"
            )
        sample_rate = 1.0 / float(np.median(positive))
    sample_rate = float(sample_rate)
    nyquist = sample_rate / 2.0

    fluctuation = signal_values
    highpass_cutoff = float(options.get("highpass_cutoff", 200.0))
    if signal_values.size > 32 and 0.0 < highpass_cutoff < nyquist:
        fluctuation = butterworth_highpass(
            signal_values, highpass_cutoff, sample_rate, order=4, zero_phase=True
        )
    elif highpass_cutoff > 0.0:
        # A cut-off the record cannot honour leaves the trend in and the map is
        # the raw trace's, which the warning says; a cut-off <= 0 is the
        # caller's opt-out.
        _warn_at_caller(
            f"interferometer_spectrogram: the {highpass_cutoff:g} Hz trend high-pass is not "
            f"applied ({signal_values.size} samples, Nyquist {nyquist:g} Hz); the map is "
            "of the unfiltered line density"
        )

    window_size = options.get("window_size") or options.get("nperseg")
    if window_size is None:
        target_df = float(options.get("target_df", 300.0))
        window_size = max(64, int(round(sample_rate / target_df)))
        window_size -= window_size % 2
    else:
        window_size = int(window_size)
    time_resolution = options.get("time_resolution")
    time_resolution = int(time_resolution) if time_resolution else max(1, window_size // 40)

    method = _spectrogram_method(options, "interferometer_spectrogram")
    result = _spectrogram_result(
        time, fluctuation,
        method=method,
        sample_rate=sample_rate, options=options,
        window_hint=window_size, resolution_hint=time_resolution,
    )
    return Spectrogram.from_result(
        result,
        max_frequency=_display_ceiling(result, options),
        cmap=options.get("cmap", "turbo"),
        title=_channel_label(ods, "interferometer.channel.{i}.name", index, f"channel {index}"),
        value_label=_spectrogram_value_label("Fluctuation Magnitude", method),
    )


_MIRNOV_PROBES = "magnetics.b_field_pol_probe"


def _toroidal_phase_channels(ods: Any) -> tuple[list[int], np.ndarray]:
    """Probes that carry both a toroidal angle and a waveform, with their angles."""
    indices: list[int] = []
    angles: list[float] = []
    for index in range(_count(ods, _MIRNOV_PROBES)):
        # position.phi only: `toroidal_angle` is an orientation field in the DD;
        # falling back to it would hide a mapper that writes a position there.
        angle = _finite_scalar(_get(ods, f"{_MIRNOV_PROBES}.{index}.position.phi"))
        if angle is None:
            continue
        signal = _array(ods, f"{_MIRNOV_PROBES}.{index}.voltage.data")
        if signal is None or signal.size < 2:
            continue
        indices.append(index)
        angles.append(float(angle))
    return indices, np.asarray(angles, dtype=float)


#: Two probes count as one poloidal position within this distance, in metres.
#: Positions come from a machine description in metres on a sub-metre machine,
#: so this separates genuinely different mounting rows without splitting one
#: row over a rounding difference.
_PHASE_POSITION_TOLERANCE_M = 0.005


def _poloidal_position_key(ods: Any, index: int) -> tuple[int, int] | None:
    """Which poloidal mounting position a probe sits at, or ``None``.

    ``None`` when the input does not say.  Those probes are kept together as
    one group rather than dropped: an ODS that omits ``position.r``/``.z``
    cannot be separated by poloidal position, and refusing to fit it would
    reject synthetic and reduced inputs that are a single toroidal array by
    construction.
    """
    r = _finite_scalar(_get(ods, f"{_MIRNOV_PROBES}.{index}.position.r"))
    z = _finite_scalar(_get(ods, f"{_MIRNOV_PROBES}.{index}.position.z"))
    if r is None or z is None:
        return None
    return (
        int(round(r / _PHASE_POSITION_TOLERANCE_M)),
        int(round(z / _PHASE_POSITION_TOLERANCE_M)),
    )


def _waveform_fingerprint(ods: Any, index: int) -> bytes | None:
    """A digest of one probe's stored samples, or ``None`` if it has none."""
    import hashlib

    values = _array(ods, f"{_MIRNOV_PROBES}.{index}.voltage.data")
    if values is None:
        return None
    samples = np.ascontiguousarray(np.asarray(values, dtype=float))
    return hashlib.blake2b(samples.tobytes(), digest_size=16).digest()


def _carries_no_signal(ods: Any, index: int) -> bool:
    """True when a probe's stored samples are constant: no phase to measure.

    A dead or unplugged digitiser channel records a constant -- often zero --
    and two of them are byte-identical without being one acquisition published
    twice.  They are "no signal", not "copies".
    """
    values = _array(ods, f"{_MIRNOV_PROBES}.{index}.voltage.data")
    if values is None:
        return False
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return finite.size == 0 or float(np.ptp(finite)) == 0.0


def _distinct_acquisitions(
    ods: Any, indices: Sequence[int], angles: np.ndarray
) -> tuple[list[int], np.ndarray, list[int], list[int]]:
    """Drop entries that repeat another entry's waveform sample for sample.

    One acquired channel published twice is one measurement, whatever angles
    its two entries declare.  VEST DAQ field 171 was once mapped into
    ``b_field_pol_probe`` both as equilibrium probe ``C2-05`` at 195 deg and as
    a ``:phase_reference`` at 75 deg; a fit across the two "measured" a phase
    difference of exactly zero and returned an ``n`` that was an identity.
    The metadata cannot say which entries share a DAQ
    field, so the data is asked: byte-identical samples are one channel.

    Copies declaring one angle collapse to the first.  Copies declaring
    *different* angles are all dropped -- the input contradicts itself about
    where that channel is, and a fit must not pick an answer for it.

    A channel whose samples are constant (a dead or unplugged digitiser input)
    is set aside first as carrying no signal: two such channels are identical
    without being one acquisition, and neither has a phase to fit.  Returns the
    kept indices, their angles, the indices dropped as copies and the indices
    dropped as carrying no signal.
    """
    by_print: dict[bytes, list[int]] = {}
    order: list[bytes | int] = []
    silent = [int(index) for index in indices if _carries_no_signal(ods, index)]
    for index in indices:
        if int(index) in silent:
            continue
        digest = _waveform_fingerprint(ods, index)
        if digest is None:
            order.append(index)
            continue
        if digest not in by_print:
            order.append(digest)
        by_print.setdefault(digest, []).append(index)

    position = {index: slot for slot, index in enumerate(indices)}
    kept: list[int] = []
    dropped: list[int] = []
    for key in order:
        if isinstance(key, int):
            kept.append(key)
            continue
        members = by_print[key]
        if len(members) == 1:
            kept.append(members[0])
        elif _distinct_toroidal_angles(angles[[position[m] for m in members]]).size == 1:
            kept.append(members[0])
            dropped.extend(members[1:])
        else:
            dropped.extend(members)
    kept.sort()
    return (
        kept,
        np.asarray([angles[position[i]] for i in kept], dtype=float),
        sorted(dropped),
        sorted(silent),
    )


def _toroidal_phase_group(ods: Any) -> tuple[list[int], np.ndarray]:
    """One poloidal position's probes: the set a toroidal mode fit may use.

    A toroidal mode fit compares the phase of one mode at several toroidal
    angles.  The model it minimises, ``phi = phi_0 - n * theta``, carries no
    poloidal term, so probes at different poloidal positions bring a phase
    difference it will absorb into ``n``.

    Of the groups that span more than one toroidal angle, this takes the one
    spanning the **most** angles, since that is what limits how well ``n`` can
    be separated from its aliases; ties go to the group nearest the midplane,
    then to the lowest probe index so the choice is deterministic.

    On VEST that lands on the outboard array at ``r = 0.796``: the inboard,
    side and outboard *equilibrium* arrays each sit at a single toroidal angle
    and cannot support a fit at all, while the three phase-reference Mirnov
    channels at ``z = +0.02`` (shots up to 35520) span three angles and each
    row of the outboard fluctuation array (from 44156) spans three.

    Only distinct acquisitions count: a waveform stored
    under two entries is one channel, so it can never supply the second
    toroidal position, and a constant (dead) channel supplies none -- see
    :func:`_distinct_acquisitions`.
    """
    indices, angles = _toroidal_phase_channels(ods)
    indices, angles, _, _ = _distinct_acquisitions(ods, indices, angles)
    groups: dict[tuple[int, int] | None, list[int]] = {}
    for position, index in zip((_poloidal_position_key(ods, i) for i in indices), indices):
        groups.setdefault(position, []).append(index)

    def rank(item: tuple[tuple[int, int] | None, list[int]]) -> tuple[int, float, int]:
        position, members = item
        spanned = _distinct_toroidal_angles(
            angles[[indices.index(index) for index in members]]
        ).size
        height = 0.0 if position is None else abs(position[1] * _PHASE_POSITION_TOLERANCE_M)
        return (spanned, -height, -members[0])

    if not groups:
        return [], np.asarray([], dtype=float)
    _, chosen = max(groups.items(), key=rank)
    return chosen, angles[[indices.index(index) for index in chosen]]


#: Two probes count as separated only beyond this angle, in degrees.  Stored
#: angles come from geometry computations, so a rounding difference of a
#: microdegree is one position recorded twice, not a baseline to fit across.
_PHASE_ANGLE_TOLERANCE_DEG = 1.0


def _distinct_toroidal_angles(angles: np.ndarray) -> np.ndarray:
    """The toroidal positions an array actually occupies, in degrees."""
    degrees = np.degrees(np.mod(np.asarray(angles, dtype=float), 2.0 * np.pi))
    return np.unique(np.round(degrees / _PHASE_ANGLE_TOLERANCE_DEG)) * _PHASE_ANGLE_TOLERANCE_DEG


def _toroidal_alias_period(degrees: np.ndarray) -> int | None:
    """Mode numbers this angle set cannot tell apart, or ``None`` if it can.

    Phases are read modulo 2*pi, so if every occupied angle is a multiple of
    one spacing ``d`` degrees, ``n`` and ``n + 360/d`` predict the same phase
    at every probe and no fit can separate them. Two positions 240 degrees
    apart therefore fix ``n`` only to within a step of three.
    """
    unique = np.unique(np.round(degrees, 3))
    if unique.size < 2:
        return None
    steps = np.round(np.diff(np.concatenate([unique, [360.0 + unique[0]]])) * 1e3).astype(int)
    spacing = int(np.gcd.reduce(steps))
    if spacing <= 0 or (360_000 % spacing):
        return None
    period = 360_000 // spacing
    return period if period > 1 else None


def _mirnov_phase_available(ods: Any) -> str | None:
    """Why this input cannot carry a toroidal mode fit, or ``None``.

    An array measures a mode number by comparing phases *around* the torus,
    so the requirement is two probes at genuinely different toroidal angles
    that both recorded something on one timebase -- facts about the data, not
    about which paths exist, which is why they are answered here rather than
    declared. The timebase is part of it because phases read off two
    differently digitised waveforms are not comparable sample by sample, and
    a fit that discovered this only while building would have been advertised
    already.
    """
    indices, angles = _toroidal_phase_group(ods)
    if len(indices) < 2 or _distinct_toroidal_angles(angles).size < 2:
        return (
            "two or more Mirnov probes at one poloidal position and distinct toroidal "
            "angles, each carrying its own waveform (a copy of another probe's samples "
            "is the same channel, not a second position, and a constant one carries no "
            "signal)"
        )
    kept, _ = _shared_timebase_probes(ods, indices)
    if len(kept) < 2 or _distinct_toroidal_angles(
        angles[[indices.index(index) for index in kept]]
    ).size < 2:
        return (
            "two or more Mirnov probes at distinct toroidal angles sharing one timebase"
        )
    return None


def _shared_timebase_probes(ods: Any, indices: Sequence[int]) -> tuple[list[int], np.ndarray | None]:
    """The probes of ``indices`` that share the first usable timebase.

    One timebase per figure: a probe digitised differently is not comparable
    phase by phase, so it is left out rather than resampled into agreement.
    """
    axis: np.ndarray | None = None
    kept: list[int] = []
    for index in indices:
        values = _array(ods, f"{_MIRNOV_PROBES}.{index}.voltage.data")
        times = _first_time(
            ods, (f"{_MIRNOV_PROBES}.{index}.voltage.time", "magnetics.time"), i=index
        )
        if values is None or times is None or times.size != values.size:
            continue
        if axis is None:
            axis = times
            steps = np.diff(axis)
            steps = steps[np.isfinite(steps) & (steps > 0.0)]
            # Half a sample: beyond it the two records are different instants.
            slack = 0.5 * float(np.median(steps)) if steps.size else 0.0
        elif times.size != axis.size or not np.allclose(times, axis, rtol=0.0, atol=slack):
            # The TIMES are compared, not the record length: two digitisers
            # with equal length and a trigger offset are not one timebase, and
            # the offset would be fitted as toroidal phase (cold review plot G10).
            continue
        kept.append(index)
    return kept, axis


#: One colour per fitted band, so a band and its fit are read together.
_PHASE_BAND_COLOURS = (palette(0), palette(8), palette(3), palette(2), palette(1))


def _build_mirnov_spatial_phase(
    ods: Any,
    *,
    time: float | None = None,
    frequencies: Any = None,
    num_modes: int = 2,
    candidate_n: Any = None,
    channels: Any = None,
    window_size: int = 500,
    show_fit: bool = True,
    preprocess: bool = True,
    **_: Any,
) -> Profile1D:
    """Measured toroidal phase per fluctuation band, and the fitted ``n`` lines.

    The phases of one band, read around the torus, fall on a line of slope
    ``-n``; ``show_fit`` draws that line, wrapped at the +-180 degree
    boundary the same way the measurement is.  Nothing is drawn that the
    caller did not ask for: with ``show_fit=False`` the points stand alone
    (the ``PowerSpectrum.fits`` rule).

    The title states how many *distinct* toroidal positions the array
    offered, because that is what limits the answer: a wrapped phase read at
    two positions fits every ``n`` that differs by the aliasing period, so a
    number from two positions identifies a mode only with an assumption the
    plot cannot make for the reader.  The packaged 39915 shot has none: it falls
    in the 35521-44155 gap where no toroidal array recorded.
    """
    from vaft.process.magnetics import mirnov_preprocess_signal, toroidal_phase_fit_at_time

    if channels is None:
        # One poloidal position, chosen from the geometry (see
        # _toroidal_phase_group: the fit model has no poloidal term).
        indices, angles = _toroidal_phase_group(ods)
    else:
        # An explicit choice is honoured across poloidal positions: the caller
        # has named the probes and may be comparing rows deliberately. It is
        # still checked against what the input actually offers.
        candidates, candidate_angles = _toroidal_phase_channels(ods)
        wanted = [int(channel) for channel in np.atleast_1d(channels)]
        unknown = [channel for channel in wanted if channel not in candidates]
        if unknown:
            raise ValueError(
                f"channels {unknown} carry no toroidal angle and waveform; this input "
                f"offers {candidates}"
            )
        angles = candidate_angles[[candidates.index(channel) for channel in wanted]]
        indices = wanted
        # Naming probes does not make copies of one waveform into two
        # positions: a fit across them measures a signal against itself.
        _, _, copies, silent = _distinct_acquisitions(ods, indices, angles)
        if silent:
            raise ValueError(
                f"channels {silent} carry no signal: their samples are constant (a dead "
                "or unplugged channel), so they have no phase to fit"
            )
        if copies:
            raise ValueError(
                f"channels {copies} repeat another named channel's samples exactly; "
                "one acquisition cannot supply two toroidal positions (issues #724, #825)"
            )
    reason = _mirnov_phase_available(ods) if channels is None else None
    if reason:
        raise ValueError(f"a toroidal mode fit needs {reason}")

    kept, axis = _shared_timebase_probes(ods, indices)
    dropped = len(indices) - len(kept)
    if axis is None or len(kept) < 2:
        raise ValueError(
            "a toroidal mode fit needs two probes sharing one timebase; this input has "
            f"{len(kept)}"
        )
    signals = [_array(ods, f"{_MIRNOV_PROBES}.{index}.voltage.data") for index in kept]
    angles = angles[[indices.index(index) for index in kept]]
    sample_rate = 1.0 / float(np.median(np.diff(axis))) if axis.size > 1 else 1.0
    _, center_time, stamp = resolve_time_sample(axis, time)
    stacked = np.vstack([
        mirnov_preprocess_signal(values, sample_rate=sample_rate) if preprocess else values
        for values in signals
    ])
    result = toroidal_phase_fit_at_time(
        axis, stacked, angles,
        center_time=center_time,
        sample_rate=sample_rate,
        window_size=int(window_size),
        frequencies=frequencies,
        num_modes=int(num_modes),
        **({"candidate_n": tuple(candidate_n)} if candidate_n is not None else {}),
    )

    degrees = np.degrees(np.mod(result.toroidal_angle, 2.0 * np.pi))
    occupied = _distinct_toroidal_angles(result.toroidal_angle)
    positions = int(occupied.size)
    period = _toroidal_alias_period(occupied)
    order = np.argsort(degrees)
    series: list[Series] = []
    for position, mode in enumerate(result.modes):
        # An angle set that is a multiple of one spacing cannot separate mode
        # numbers a period apart, so the label says so rather than presenting
        # whichever member of the family the search happened to reach first.
        aliased = period is not None and sum(
            1 for candidate in np.asarray(result.candidate_n).ravel()
            if (int(candidate) - int(mode.n)) % period == 0
        ) > 1
        band = f"{mode.frequency / 1e3:.1f} kHz, n={mode.n}" + (
            f" (mod {period})" if aliased else ""
        )
        # A band and its own fitted line share a colour, so which line belongs
        # to which measurement is visible without reading the legend.
        colour = _PHASE_BAND_COLOURS[position % len(_PHASE_BAND_COLOURS)]
        series.append(Series(
            x=degrees[order],
            y=np.degrees(mode.phase)[order],
            label=band,
            channel=band,
            style={"marker": "o", "linestyle": "none", "color": colour},
        ))
        if show_fit:
            dense = np.linspace(0.0, 360.0, 721)
            fitted = np.degrees(
                np.angle(np.exp(1j * (mode.intercept - mode.n * np.deg2rad(dense))))
            )
            x_fit, y_fit = _with_phase_jumps(dense, fitted)
            series.append(Series(
                x=x_fit, y=y_fit, label=band, channel=band, role="fit",
                style={"linestyle": "--", "color": colour},
            ))
    return Profile1D(
        series=tuple(series),
        coordinate_label="Toroidal angle phi [deg]",
        y_label="Toroidal phase",
        y_unit="deg",
        title=(
            f"Toroidal mode phase at t = {center_time * 1e3:.2f} ms ({stamp}) — "
            f"{len(kept)} probes at {positions} toroidal "
            f"position{'' if positions == 1 else 's'}"
            + (f", {dropped} on another timebase left out" if dropped else "")
        ),
        x_limits=(0.0, 360.0),
    )


def _with_phase_jumps(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Break a wrapped phase line at the +-180 degree jumps, with NaN gaps."""
    x_out: list[float] = [float(x[0])]
    y_out: list[float] = [float(y[0])]
    for index in range(1, x.size):
        if abs(float(y[index] - y[index - 1])) > 180.0:
            x_out.append(np.nan)
            y_out.append(np.nan)
        x_out.append(float(x[index]))
        y_out.append(float(y[index]))
    return np.asarray(x_out), np.asarray(y_out)


#: Identifier prefix written by :mod:`vaft.machine_mapping.impa`.  IMPA probes
#: are located semantically so their position in the probe array can change.
_IMPA_IDENTIFIER_PREFIX = "impa:"


#: The array lands in whichever magnetics node matches its mounting.
_IMPA_PROBE_NODES = ("magnetics.b_field_tor_probe", "magnetics.b_field_pol_probe")


def _impa_probe_node(ods: Any) -> str:
    """Return the magnetics node holding IMPA channels for this ODS."""
    for node in _IMPA_PROBE_NODES:
        for index in range(_count(ods, node)):
            identifier = _get(ods, f"{node}.{index}.identifier")
            if identifier is not None and str(identifier).startswith(_IMPA_IDENTIFIER_PREFIX):
                return node
    return _IMPA_PROBE_NODES[-1]


def _impa_probe_indices(ods: Any, node: str | None = None) -> list[int]:
    """Return the probe indices holding IMPA channels, in array order."""
    node = node or _impa_probe_node(ods)
    indices = []
    for index in range(_count(ods, node)):
        identifier = _get(ods, f"{node}.{index}.identifier")
        if identifier is not None and str(identifier).startswith(_IMPA_IDENTIFIER_PREFIX):
            indices.append(index)
    return indices


def _build_impa_lines(ods: Any, *, quantity: str = "field", **_: Any) -> LineSeries:
    """Build per-channel IMPA traces for the compensated field or raw voltage."""
    node = _impa_probe_node(ods)
    toroidal = node.endswith("b_field_tor_probe")
    field_label = "Bt" if toroidal else "Bz"
    label, unit = (field_label, "T") if quantity == "field" else ("Probe voltage", "V")
    series = []
    for index in _impa_probe_indices(ods, node):
        prefix = f"{node}.{index}"
        values = _array(ods, f"{prefix}.{quantity}.data")
        if values is None:
            continue
        time = _first_time(ods, (f"{prefix}.{quantity}.time", "magnetics.time"))
        if time is None or time.size != values.size:
            time = np.arange(values.size, dtype=float)
        name = _get(ods, f"{prefix}.name") or f"IMPA {index}"
        series.append(Series(x=time, y=values, label=str(name)))
    return LineSeries(
        series=tuple(series),
        x_label="Time",
        x_unit="s",
        y_label=label,
        y_unit=unit,
        title=f"IMPA calibrated {field_label}" if quantity == "field" else "IMPA raw voltage",
    )


def _build_impa_tf_profile(ods: Any, *, time: float | None = None, **_: Any) -> Profile1D:
    """IMPA field against probe radius, next to the 1/R toroidal-field model.

    Channel order, polarity and a mis-fitted radial position all show up as a
    departure from the smooth 1/R curve.
    """
    # The compensated field is preferred, but a shot whose calibration was
    # rejected has none -- and that is exactly when the shape check matters
    # most, so fall back to the raw voltage.
    node = _impa_probe_node(ods)
    quantity = "field"
    if not any(
        _array(ods, f"{node}.{index}.field.data") is not None
        for index in _impa_probe_indices(ods, node)
    ):
        quantity = "voltage"

    radii, values = [], []
    axis = None
    selected_time = None
    for index in _impa_probe_indices(ods, node):
        prefix = f"{node}.{index}"
        radius = _get(ods, f"{prefix}.position.r")
        trace = _array(ods, f"{prefix}.{quantity}.data")
        if radius is None or trace is None:
            continue
        if axis is None:
            axis = _first_time(ods, (f"{prefix}.{quantity}.time", "magnetics.time"))
        # No time= takes the middle sample, as every other time= plot does.
        # It used to take sample 0, which in voltage mode is the offset sample
        # itself: every plotted value was exactly 0 (issue #2270).
        if axis is not None and np.all(np.isfinite(axis)):
            sample, selected_time, _ = resolve_time_sample(axis, time)
        elif axis is not None and time is None and np.any(np.isfinite(axis)):
            # A gap in the time base: the middle of the finite samples.
            finite = np.flatnonzero(np.isfinite(axis))
            sample = int(finite[finite.size // 2])
            selected_time = float(axis[sample])
        elif axis is not None:
            sample, selected_time, _ = resolve_time_sample(axis, time)  # raises, naming the gap
        else:
            sample = trace.size // 2
        if quantity == "voltage":
            # Hall probes sit on a large zero-field offset; remove it with the
            # same first-sample convention the processing uses so the shape
            # comparison is fair.
            trace = trace - trace[0]
        radii.append(float(radius))
        values.append(float(trace[min(sample, trace.size - 1)]))

    series = []
    if radii:
        order = np.argsort(radii)
        r_array = np.asarray(radii)[order]
        b_array = np.asarray(values)[order]
        series.append(
            Series(
                x=r_array,
                y=b_array,
                label="IMPA measurement",
                style={"marker": "o", "linestyle": "none"},
            )
        )
        model_r = np.linspace(max(r_array.min() * 0.8, 1e-3), r_array.max() * 1.2, 201)
        tf_current = _array(ods, "tf.coil.0.current.data")
        tf_time = _first_time(ods, ("tf.time",))
        if quantity == "field" and tf_current is not None and tf_time is not None and selected_time is not None:
            # The model takes the TF current at the probes' own sample time.
            sample = resolve_time_sample(tf_time, selected_time)[0]
            current = float(tf_current[min(sample, tf_current.size - 1)])
            series.append(
                Series(
                    x=model_r,
                    y=4.0e-7 * np.pi * 24 * current / (2.0 * np.pi * model_r),
                    label="mu0 N I / 2 pi R",
                )
            )
        elif np.all(np.isfinite(b_array)) and b_array[-1] != 0.0:
            # Raw volts cannot carry the absolute model, so compare the shape
            # only, anchored on the outermost channel.
            series.append(
                Series(
                    x=model_r,
                    y=b_array[-1] * r_array[-1] / model_r,
                    label="1/R shape (scaled)",
                    style={"linestyle": "--"},
                )
            )

    label, unit = (
        ("Bt" if node.endswith("b_field_tor_probe") else "Bz", "T")
        if quantity == "field"
        else ("Probe voltage", "V")
    )
    return Profile1D(
        series=tuple(series),
        coordinate_label="R [m]",
        y_label=label,
        y_unit=unit,
        title="IMPA radial profile against the toroidal-field model"
        + ("" if selected_time is None else f" at t = {selected_time * 1e3:.2f} ms"),
    )


def _build_lines_of_sight(
    ods: Any,
    *,
    channels: Any = None,
    label_channels: bool = True,
    include_wall: bool = True,
    **_: Any,
) -> GeometryLayers:
    """Soft X-ray lines of sight, drawn as one segment per channel.

    ``label_channels=False`` collapses the per-channel legend entries into a
    single one, which is what a composed machine view wants: forty labelled
    sight lines orient nobody. ``include_wall=False`` leaves the wall to the
    caller so a composite does not draw it twice.
    """
    template = "soft_x_rays.channel.{i}.line_of_sight.first_point.r"
    indices = _resolve_indices(ods, template, channels)
    layers: list[GeometryLayer] = []
    for index in indices:
        base = f"soft_x_rays.channel.{index}.line_of_sight"
        first_r = _get(ods, f"{base}.first_point.r")
        first_z = _get(ods, f"{base}.first_point.z")
        second_r = _get(ods, f"{base}.second_point.r")
        second_z = _get(ods, f"{base}.second_point.z")
        if None in (first_r, first_z, second_r, second_z):
            continue
        layers.append(
            GeometryLayer(
                r=[float(first_r), float(second_r)],
                z=[float(first_z), float(second_z)],
                kind="polyline",
                label=(
                    _channel_label(
                        ods, "soft_x_rays.channel.{i}.name", index, f"ch{index}"
                    )
                    if label_channels
                    else ("Soft X-ray LOS" if not layers else "")
                ),
                style={"lw": 0.8} if label_channels else {"lw": 0.6, "color": palette(7)},
            )
        )
    if include_wall:
        layers.extend(_wall_layers(ods))
    return GeometryLayers(layers=tuple(layers), title="Soft X-ray Lines of Sight")


def _wall_layers(ods: Any) -> list[GeometryLayer]:
    template = "wall.description_2d.0.limiter.unit.{i}.outline.r"
    layers = []
    for index in _resolve_indices(ods, template, None):
        r = _array(ods, template.format(i=index))
        z = _array(ods, f"wall.description_2d.0.limiter.unit.{index}.outline.z")
        if r is None or z is None or r.size != z.size:
            continue
        layers.append(
            GeometryLayer(r=r, z=z, kind="polygon", style={"color": "feature:wall", "lw": 1.0})
        )
    return layers


def _wall_radii(ods: Any) -> tuple[list[float], str]:
    """Every wall radius available, with the description it came from.

    ``_wall_layers`` reads only the limiter description. The top view also has
    to work for an ODS that describes a vessel instead, otherwise plot discovery
    advertises a view that then raises. The label is returned alongside because
    "limiter" and "vessel" are different surfaces and must not be conflated.
    """
    radii: list[float] = []
    for layer in _wall_layers(ods):
        radii.extend(float(value) for value in np.asarray(layer.r).ravel())
    if radii:
        return radii, "Limiter"
    for template in (
        "wall.description_2d.0.vessel.unit.{i}.annular.outline_inner.r",
        "wall.description_2d.0.vessel.unit.{i}.annular.outline_outer.r",
        "wall.description_2d.0.vessel.unit.{i}.annular.centreline.r",
        "wall.description_2d.0.vessel.unit.{i}.element.{j}.outline.r",
    ):
        for index in _resolve_indices(ods, template, None):
            values = _array(ods, template.format(i=index, j=0))
            if values is not None:
                radii.extend(float(value) for value in np.asarray(values).ravel())
    return radii, "Vessel"


def _element_outlines(ods: Any, base: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """The poloidal cross-section of every element under ``base`` (a coil or loop).

    IMAS describes a conductor element either as an explicit ``outline`` or as
    a ``rectangle`` (centre, width, height); VEST stores every PF coil turn as
    a rectangle, so reading outlines alone finds no coil at all.  Both forms
    are read, for every element rather than the first, and a form is accepted
    on presence rather than on the ``geometry_type`` code so a description
    that stores the shape but not the code still draws.
    """
    outlines = []
    for index in range(_count(ods, f"{base}.element")):
        geometry = f"{base}.element.{index}.geometry"
        r = _array(ods, f"{geometry}.outline.r")
        z = _array(ods, f"{geometry}.outline.z")
        if r is not None and z is not None and r.size == z.size and r.size >= 3:
            outlines.append((r, z))
            continue
        centre_r = _get(ods, f"{geometry}.rectangle.r")
        centre_z = _get(ods, f"{geometry}.rectangle.z")
        width = _get(ods, f"{geometry}.rectangle.width")
        height = _get(ods, f"{geometry}.rectangle.height")
        if None in (centre_r, centre_z, width, height):
            continue
        r0, z0, w, h = (float(np.asarray(v, dtype=float).ravel()[0]) for v in (centre_r, centre_z, width, height))
        outlines.append((
            np.array([r0 - w / 2, r0 + w / 2, r0 + w / 2, r0 - w / 2]),
            np.array([z0 - h / 2, z0 - h / 2, z0 + h / 2, z0 + h / 2]),
        ))
    return outlines


def _element_groups(
    outlines: Sequence[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a coil's elements into spatially separate groups.

    Elements are chained by proximity: two belong together when their centres
    are within a few element sizes of each other.  Returns the concatenated
    ``(r, z)`` of each group.
    """
    centres = np.array([[r.mean(), z.mean()] for r, z in outlines], dtype=float)
    sizes = np.array([max(np.ptp(r), np.ptp(z)) for r, z in outlines], dtype=float)
    reach = max(3.0 * float(np.median(sizes)) if sizes.size else 0.0, 0.05)
    remaining = list(range(len(outlines)))
    groups = []
    while remaining:
        members = [remaining.pop(0)]
        frontier = list(members)
        while frontier:
            current = frontier.pop()
            near = [i for i in remaining
                    if np.hypot(*(centres[i] - centres[current])) <= reach]
            for i in near:
                remaining.remove(i)
            members.extend(near)
            frontier.extend(near)
        groups.append((
            np.concatenate([outlines[i][0] for i in members]),
            np.concatenate([outlines[i][1] for i in members]),
        ))
    return groups


def _build_pf_coil_geometry(ods: Any, *, collective: bool = False, **options: Any) -> GeometryLayers:
    """Every PF coil's cross-section, one colour and one legend entry per coil.

    A coil is drawn as all of its elements (VEST's PF1 alone has 158 turns) in
    one colour, with its name annotated at the centroid of what it draws.
    ``collective=True`` -- the composed machine view -- keeps one legend entry
    for the whole ``pf_active`` set and lets the annotations name the coils.
    """
    layers: list[GeometryLayer] = []
    labelled_set = False
    for index in range(_count(ods, "pf_active.coil")):
        outlines = _element_outlines(ods, f"pf_active.coil.{index}")
        if not outlines:
            continue
        name = _channel_label(ods, "pf_active.coil.{i}.name", index, f"PF{index + 1}")
        # A collective coil set is a feature; per-coil colours are Matplotlib's
        # current cycle, which already follows a theme.
        color = "feature:coil" if collective else f"C{index % 10}"
        for position, (r, z) in enumerate(outlines):
            if collective:
                label = "" if labelled_set else "PF coils"
                labelled_set = True
            else:
                label = name if position == 0 else ""
            layers.append(GeometryLayer(r=r, z=z, kind="polygon", label=label,
                                        style={"color": color, "lw": 0.8}))
        # A coil is annotated once per group of elements it draws: VEST stores
        # an up/down pair as one coil, and one label at the centroid of both
        # halves would sit on the midplane naming nothing.
        for r_group, z_group in _element_groups(outlines):
            layers.append(GeometryLayer(
                r=[float(r_group.max())], z=[float(z_group.mean())], kind="text", label=name,
                style={"color": color, "fontsize": "x-small", "ha": "left",
                       "xytext": (3, 0), "textcoords": "offset points"},
            ))
    if not layers:
        raise ValueError(
            "pf_active stores no coil element geometry (neither rectangle nor outline)"
        )
    # Standing alone, every coil is named beside itself: no legend needed.
    return GeometryLayers(layers=tuple(layers), title=options.get("title", "PF Coils"), legend=collective)


def _build_passive_structure_geometry(ods: Any, **options: Any) -> GeometryLayers:
    """The passive conducting structure as one structure.

    ``pf_passive`` breaks the structure into loops for the circuit model -- 950
    of them on VEST, named only by the vessel segment they belong to -- so one
    legend entry per loop would list the same eleven names ninety times over.
    Every loop element is drawn in one colour under a single legend entry.
    """
    layers: list[GeometryLayer] = []
    for index in range(_count(ods, "pf_passive.loop")):
        for r, z in _element_outlines(ods, f"pf_passive.loop.{index}"):
            layers.append(GeometryLayer(
                r=r, z=z, kind="polygon",
                label="" if layers else "Passive structure",
                style={"color": "feature:passive", "lw": 0.5},
            ))
    if not layers:
        raise ValueError(
            "pf_passive stores no loop element geometry (neither rectangle nor outline)"
        )
    return GeometryLayers(layers=tuple(layers), title=options.get("title", "Passive Structure"))


def _diverging_rgba(value: float) -> tuple[float, float, float, float]:
    """Blue (-1) through white (0) to red (+1); no Matplotlib in the backend."""
    v = max(-1.0, min(1.0, float(value)))
    if v >= 0.0:
        return (1.0, 1.0 - 0.85 * v, 1.0 - 0.85 * v, 1.0)
    return (1.0 + 0.85 * v, 1.0 + 0.85 * v, 1.0, 1.0)


def _wall_mode_basis(ods: Any, options: Mapping[str, Any]):
    basis = options.get("basis")
    if basis is None:
        from vaft.omas.process_wrapper import compute_wall_mode_basis_ods

        basis = compute_wall_mode_basis_ods(
            ods, remap_em_coupling=bool(options.get("remap_em_coupling", False))
        )
    return basis


def _build_wall_mode_shape(ods: Any, **options: Any) -> GeometryLayers:
    """One segment-local wall eigenmode drawn on the passive structure.

    ``segment`` (default: the first) and ``mode`` (default 0, the slowest of
    that segment) pick the mode; ``basis`` accepts a precomputed
    ``WallModeBasis`` so a survey of many modes builds it once.  Loops of the
    chosen segment are coloured by their signed current relative to the
    segment's largest, every other loop is grey, and the title carries the
    mode's decay time.
    """
    basis = _wall_mode_basis(ods, options)
    segment_id = options.get("segment") or basis.segments[0].id
    segment = basis.segment(str(segment_id))
    mode = int(options.get("mode", 0))
    if not 0 <= mode < segment.size:
        raise ValueError(f"segment {segment.id!r} has {segment.size} modes; mode {mode} does not exist")
    amplitude = segment.V[:, mode]
    amplitude = amplitude / np.max(np.abs(amplitude))
    members = {int(i): float(a) for i, a in zip(segment.index, amplitude)}

    layers: list[GeometryLayer] = []
    labelled_other = False
    labelled_segment = False
    for index in range(_count(ods, "pf_passive.loop")):
        for r, z in _element_outlines(ods, f"pf_passive.loop.{index}"):
            if index in members:
                layers.append(GeometryLayer(
                    r=r, z=z, kind="polygon",
                    label="" if labelled_segment else f"{segment.id} mode {mode}",
                    style={"color": _diverging_rgba(members[index]), "lw": 1.2},
                ))
                labelled_segment = True
            else:
                layers.append(GeometryLayer(
                    r=r, z=z, kind="polygon",
                    label="" if labelled_other else "other segments",
                    style={"color": "emphasis:faint", "lw": 0.4},
                ))
                labelled_other = True
    if not layers:
        raise ValueError("pf_passive stores no loop element geometry")
    title = options.get(
        "title", f"{segment.id} mode {mode}: tau = {segment.tau[mode] * 1e3:.2f} ms"
    )
    return GeometryLayers(layers=tuple(layers), title=title)


def _build_pf_plasma_geometry(ods: Any, **options: Any) -> GeometryLayers:
    """The plasma-current elements of ``pf_plasma`` coloured by their current.

    Every element is drawn as its outline (rectangle or polygon), coloured by
    its signed current relative to the largest at the chosen instant
    (``time``; default the instant of largest total current), with the
    limiter outline in black when the ODS carries a wall.  The title carries
    the instant and the total current the elements sum to, so a filament
    fit and an element fit of the same slice read the same way.
    """
    from vaft.omas.pf_plasma import plasma_elements

    elements = plasma_elements(ods, options.get("time"))
    outlines = _element_outlines(ods, "pf_plasma")
    if len(outlines) != elements["current"].size:
        raise ValueError("pf_plasma elements without a drawable geometry")
    scale = float(np.max(np.abs(elements["current"]))) or 1.0
    layers: list[GeometryLayer] = []
    for (r, z), current in zip(outlines, elements["current"]):
        layers.append(GeometryLayer(
            r=r, z=z, kind="polygon",
            label="" if layers else "plasma elements",
            style={"color": _diverging_rgba(current / scale), "lw": 0.8},
        ))
    wall_r = _array(ods, "wall.description_2d.0.limiter.unit.0.outline.r")
    wall_z = _array(ods, "wall.description_2d.0.limiter.unit.0.outline.z")
    if wall_r is not None and wall_z is not None and wall_r.size == wall_z.size and wall_r.size >= 3:
        layers.append(GeometryLayer(r=wall_r, z=wall_z, kind="polygon", label="limiter",
                                    style={"color": "feature:limiter", "lw": 0.8}))
    title = options.get(
        "title",
        f"plasma elements at t = {elements['time']:.4f} s: {elements['current'].size} elements, "
        f"Ip = {elements['total'] / 1e3:.1f} kA",
    )
    return GeometryLayers(layers=tuple(layers), title=title)


def _build_wall_mode_spectrum(ods: Any, **options: Any) -> Panels:
    """Decay times of every segment's modes, slowest first, per segment.

    The whole wall's global spectrum (the full-rank reduced system's) is
    drawn alongside so the reader sees how the local modes relate to it.
    """
    from vaft.omas.process_wrapper import compute_impedance_matrices_ods
    from vaft.process.wall_modes import global_time_constants

    basis = _wall_mode_basis(ods, options)
    max_modes = int(options.get("max_modes", 0)) or None
    series: list[Series] = []
    for segment in basis.segments:
        tau = segment.tau if max_modes is None else segment.tau[:max_modes]
        series.append(Series(
            x=np.arange(1, tau.size + 1, dtype=float), y=tau, label=segment.id,
            style={"marker": "o", "markersize": 3, "lw": 0.8},
        ))
    if options.get("whole_wall", True):
        _r, _l, inductance = compute_impedance_matrices_ods(ods, [])
        global_tau = global_time_constants(basis, inductance)
        if max_modes is not None:
            global_tau = global_tau[:max_modes]
        series.append(Series(
            x=np.arange(1, global_tau.size + 1, dtype=float), y=global_tau,
            label="whole wall", style={"color": "role:reference", "lw": 1.5, "ls": "--"},
        ))
    panel = LineSeries(
        series=tuple(series), x_label="mode number within segment", y_label="decay time",
        y_unit="s", log_y=True, title=options.get("title", "Passive-wall eigenmode decay times"),
    )
    return Panels(models=(panel,), ncols=1, suptitle="")


def _wall_reduction_rows(ods: Any, options: Mapping[str, Any]) -> list:
    """The convergence rows to draw: the caller's, or a fresh study on this ODS."""
    rows = options.get("rows")
    if rows is not None:
        return list(rows)
    from vaft.validation.wall_reduction import (
        DEFAULT_ORDERS,
        DEFAULT_RULES,
        observation_set,
        order_convergence,
        wall_system,
    )

    system = wall_system(ods, remap_em_coupling=bool(options.get("remap_em_coupling", False)))
    observation = observation_set(ods, n_coils=system["n_coils"])
    return order_convergence(
        system,
        observation=observation,
        rules=tuple(options.get("rules", DEFAULT_RULES)),
        orders=tuple(options.get("orders", DEFAULT_ORDERS)),
        drives=(str(options.get("drive", "shot")),),
    )


_WALL_REDUCTION_METRIC_LABELS = {
    "probe": "probe field error",
    "flux_loop": "flux-loop error",
    "boundary_psi": "boundary psi error",
    "boundary_b": "boundary B error",
    "grid_psi": "grid psi error",
    "current_l2": "current error (L2)",
    "current_dissipation": "current error (dissipation)",
}


def _build_wall_reduction_convergence(ods: Any, **options: Any) -> Panels:
    """Reduced-wall response error against retained order, one panel per metric.

    Every series is one selection rule; the errors are relative to
    the full wall's own contribution, so a panel reads "how much of the wall
    term the reduced model misses".  Rows come from
    :func:`vaft.validation.wall_reduction.order_convergence`, passed in as
    ``rows`` or computed here for ``drive`` (default the shot's PF programme).
    """
    rows = _wall_reduction_rows(ods, options)
    drive = str(options.get("drive", "shot"))
    metrics = tuple(options.get("metrics", ("probe", "flux_loop", "grid_psi", "current_dissipation")))
    rules: list[str] = []
    for row in rows:
        if row.get("drive") == drive and row.get("rule") != "full" and row["rule"] not in rules:
            rules.append(str(row["rule"]))
    if not rules:
        raise ValueError(f"no reduced-wall rows for drive {drive!r}")
    panels: list[LineSeries] = []
    for metric in metrics:
        series: list[Series] = []
        for rule in rules:
            entries = sorted(
                (row for row in rows if row.get("drive") == drive and row.get("rule") == rule and metric in row),
                key=lambda row: int(row["M_total"]),
            )
            if not entries:
                continue
            series.append(Series(
                x=np.array([float(row["M_total"]) for row in entries]),
                y=np.array([float(row[metric]) for row in entries]),
                label=rule, style={"marker": "o", "markersize": 3, "lw": 1.0},
            ))
        panels.append(LineSeries(
            series=tuple(series), x_label="retained modes", y_label=_WALL_REDUCTION_METRIC_LABELS.get(metric, metric),
            y_unit="1", log_y=True, title=_WALL_REDUCTION_METRIC_LABELS.get(metric, metric),
        ))
    return Panels(
        models=tuple(panels), ncols=int(options.get("ncols", 2)), share_x=True,
        suptitle=options.get("title", f"Reduced-wall convergence ({drive} drive)"),
    )


def _build_wall_reduction_map(ods: Any, **options: Any) -> Field2D:
    """The wall's poloidal flux on the equilibrium region: full, reduced, or their difference.

    ``which`` is ``"full"``, ``"reduced"`` or ``"difference"`` (default); the
    reduced wall is ``selection`` (a ``keep`` tuple or an R-orthonormal
    matrix) or else the ``rule``/``M`` pair (default ``output_weight`` at 76
    modes); ``time`` picks the instant, default the sample of largest wall
    dissipation under the shot's PF programme.  The title carries the relative
    error over the region so the map and the number travel together.
    """
    from vaft.omas.process_wrapper import compute_point_response_matrices_ods
    from vaft.process import wall_modes as wm
    from vaft.process.electromagnetics import solve_eddy_currents
    from vaft.validation.wall_reduction import _inside, wall_system

    which = str(options.get("which", "difference"))
    if which not in ("full", "reduced", "difference"):
        raise ValueError("which must be 'full', 'reduced' or 'difference'")
    system = wall_system(ods, remap_em_coupling=bool(options.get("remap_em_coupling", False)))
    basis, R_mat, M_mat, L_mat = system["basis"], system["R_mat"], system["M_mat"], system["L_mat"]
    time, drive, n_coils = system["time"], system["drive"], system["n_coils"]
    selection = options.get("selection")
    if selection is None:
        rule, M = str(options.get("rule", "output_weight")), int(options.get("M", 76))
        if rule == "moments":
            V = wm.moment_patterns(R_mat, M_mat, L_mat, max(1, int(np.ceil(M / n_coils))))[:, :M]
            label = f"{V.shape[1]} moment patterns"
        else:
            scores = wm.mode_scores(basis, R_mat, M_mat, L_mat, drive=drive, time=time)
            keep = wm.select_by_score(basis, scores[rule], M)
            V, label = basis.V(keep), f"{sum(k.size for k in keep)} modes ({rule})"
    elif isinstance(selection, np.ndarray):
        V, label = selection, f"{selection.shape[1]} patterns"
    else:
        V, label = basis.V(selection), f"{sum(np.asarray(k).size for k in selection)} modes"
    I_full = solve_eddy_currents(R_mat, L_mat, M_mat, drive, time)
    _, I_red = wm.solve_reduced_eddy(wm.combined_operators(V, R_mat, M_mat, L_mat), drive, time, V=V)
    r = np.diag(R_mat)
    if options.get("time") is None:
        index = int(np.argmax(np.sum(r[None, :] * I_full**2, axis=1)))
    else:
        index = int(np.argmin(np.abs(time - float(options["time"]))))

    outline_r = _array(ods, "wall.description_2d.0.limiter.unit.0.outline.r")
    outline_z = _array(ods, "wall.description_2d.0.limiter.unit.0.outline.z")
    nr, nz = tuple(options.get("grid_shape", (33, 49)))
    r_axis = np.linspace(float(outline_r.min()), float(outline_r.max()), int(nr))
    z_axis = np.linspace(float(outline_z.min()), float(outline_z.max()), int(nz))
    gz, gr = np.meshgrid(z_axis, r_axis, indexing="ij")
    (psi,) = compute_point_response_matrices_ods(ods, np.column_stack([gr.ravel(), gz.ravel()]), components=("psi",))
    G = psi[:, n_coils:]
    inside = _inside(gr.ravel(), gz.ravel(), outline_r, outline_z)
    full = G @ I_full[index]
    reduced = G @ I_red[index]
    error = float(np.linalg.norm((reduced - full)[inside]) / max(np.linalg.norm(full[inside]), 1e-300))
    values = {"full": full, "reduced": reduced, "difference": reduced - full}[which]
    field = np.where(inside, values, np.nan).reshape(gz.shape)
    overlay = GeometryLayer(r=outline_r, z=outline_z, label="limiter", style={"color": "feature:limiter", "lw": 0.8})
    n_levels = int(options.get("contour_levels", 15))
    if which == "difference":
        # Grid points next to a wall loop see that loop's own singular field,
        # which a few misrepresented loop currents dominate; the region error
        # in the title is the honest number, so the levels follow the bulk of
        # the map (its 98th percentile), symmetric about zero.
        scale = float(np.nanpercentile(np.abs(field), 98)) or 1e-300
        levels: Any = np.linspace(-scale, scale, n_levels)
    else:
        levels = n_levels
    return Field2D(
        r=r_axis, z=z_axis, values=field, value_label="wall psi [Wb]",
        title=options.get("title", f"wall psi, {which}: {label}\nt = {time[index]:.4f} s, region error {error:.1e}"),
        contour_levels=levels, overlays=(overlay,),
        # Percentile levels leave 2 % of the map outside them by construction;
        # without extend= contourf draws those points as holes, the same white
        # as the mask outside the limiter (cold review plot G9).
        extend="both" if which == "difference" else "neither",
    )


def _build_machine_poloidal(ods: Any, **options: Any) -> GeometryLayers:
    """Compose wall, coils, passive structure and diagnostics into one view.

    ``overlay=`` selects the parts (:data:`MACHINE_OVERLAYS`); everything the
    input supports is drawn when the caller names nothing.
    """
    names = (
        DEFAULT_MACHINE_OVERLAYS if options.get("overlay") is None
        else _overlay_option(options, MACHINE_OVERLAYS)
    )
    if "equilibrium_section" in names:
        if len(names) != 1:
            raise ValueError("equilibrium_section is a complete composed view; select it alone")
        from vaft.plot.equilibrium_section import DEFAULT_SECTION_PHI, DEFAULT_FLUX_LEVELS, build_equilibrium_section

        # The R-Z recipe has no time axis, so validate_options refuses time=
        # before this builder runs; the kernel's time= stays reachable through
        # build_equilibrium_section itself (0.8.0 delta-19b C-F4).
        return build_equilibrium_section(
            ods, time_slice=options.get("time_slice"),
            section_phi=float(options.get("section_phi", DEFAULT_SECTION_PHI)),
            flux_surface_levels=tuple(options.get("flux_surface_levels", DEFAULT_FLUX_LEVELS)),
        ).rz
    names = tuple(dict.fromkeys((*names, *(MACHINE_DIAGNOSTICS if "diagnostics" in names else ()))))
    layers: list[GeometryLayer] = list(_wall_layers(ods)) if "wall" in names else []
    # Coils and passive structure are drawn as sets: the composed view names
    # the machine's parts, not 950 loops and 400 coil turns one by one.
    if "passive" in names and entry_supports(ods, "passive_structure_geometry_poloidal"):
        layers.extend(_build_passive_structure_geometry(ods).layers)
    if "coils" in names and entry_supports(ods, "pf_coil_geometry_poloidal"):
        layers.extend(_build_pf_coil_geometry(ods, collective=True).layers)
    if "magnetics" in names and entry_supports(ods, "magnetics_geometry_poloidal"):
        layers.extend(_build_geometry(
            ods, RECIPES["magnetics_geometry_poloidal"],
            **{k: v for k, v in options.items() if k != "overlay"},
        ).layers)
    from vaft.plot.machine_geometry import MACHINE_GEOMETRY_FAMILIES

    selected = tuple(family for family in MACHINE_GEOMETRY_FAMILIES
                     if family in names or (options.get("overlay") is None and
                                            family in ("coils_non_axisymmetric", "ec_launchers", "nbi"))
                     or (family == "coils_non_axisymmetric" and "coils" in names))
    shared = _shared_machine_view(ods, "rz", options, selected)
    layers.extend(shared.layers)
    if not layers:
        stored = _stored_undrawable_families(ods, options, selected)
        if stored:
            raise ValueError(
                f"machine geometry {', '.join(stored)} is stored but none of its "
                "records can be drawn in the R-Z view (a position without a height)"
            )
        raise ValueError(
            "none of the poloidal machine geometry IDS (wall, pf_active, "
            "pf_passive, magnetics, thomson_scattering, charge_exchange, "
            "soft_x_rays) are present"
        )
    return GeometryLayers(layers=tuple(layers), title=_machine_view_title("Machine Cross-section", shared))


def _interferometer_poloidal_layers(ods: Any) -> list[GeometryLayer]:
    """Keep reflected three-point chords as paths, never local density points."""
    return _shared_los_poloidal_layers(
        ods, "interferometer", "Interferometer LOS",
        {"color": palette(4), "linestyle": "--", "lw": 0.9},
    )


def _shared_los_poloidal_layers(
    ods: Any, family: str, label: str, style: Mapping[str, Any]
) -> list[GeometryLayer]:
    """Project stored Cartesian LOS legs into R-Z, preserving reflections."""
    from vaft.plot.machine_geometry import machine_geometry_registry, project_machine_geometry

    layers = []
    for record in machine_geometry_registry(ods, families=(family,)):
        layer = project_machine_geometry(record, "rz")
        if layer is not None:
            layers.append(replace(layer, label=label if not layers else "", style=style))
    return layers


def _langmuir_poloidal_layers(ods: Any) -> list[GeometryLayer]:
    """Draw only probes with explicit mapped R and Z locations."""
    from vaft.plot.machine_geometry import machine_geometry_registry

    points = [(float(record.r[0]), float(record.z[0]))
              for record in machine_geometry_registry(ods, families=("langmuir_probes",))]
    if not points:
        return []
    return [GeometryLayer(
        r=np.asarray([point[0] for point in points]),
        z=np.asarray([point[1] for point in points]),
        kind="points", label="Triple Langmuir probes",
        style={"color": palette(5), "marker": "^", "markersize": 5},
    )]


def _boundary_extent(ods: Any, time_slice: int) -> tuple[float, float] | None:
    r = _array(ods, f"equilibrium.time_slice.{time_slice}.boundary.outline.r")
    if r is None:
        return None
    return float(np.nanmin(r)), float(np.nanmax(r))


def _ring(radius: float, points: int = 181) -> tuple[np.ndarray, np.ndarray]:
    angle = np.linspace(0.0, 2.0 * np.pi, points)
    return radius * np.cos(angle), radius * np.sin(angle)


def _build_equilibrium_topview(
    ods: Any, *, time_slice: int = 0, **_: Any
) -> GeometryLayers:
    """Project the plasma boundary onto the machine top view as two rings."""
    extent = _boundary_extent(ods, time_slice)
    if extent is None:
        raise ValueError(
            f"equilibrium.time_slice.{time_slice}.boundary.outline.r is not available"
        )
    inner, outer = extent
    layers = []
    for radius, label in ((outer, "Plasma outboard"), (inner, "Plasma inboard")):
        x, y = _ring(radius)
        layers.append(
            GeometryLayer(
                r=x, z=y, kind="polyline", label=label, style={"color": "feature:boundary"}
            )
        )
    return GeometryLayers(
        layers=tuple(layers),
        x_label="x [m]",
        y_label="y [m]",
        title="Plasma Top View",
    )


def _pellet_positions(ods: Any, time_slice: int) -> list[tuple[float, float]]:
    """Return ``(r, phi)`` for each pellet path's first point at ``time_slice``."""
    positions = []
    pellet_count = _count(ods, f"pellets.time_slice.{time_slice}.pellet")
    for index in range(pellet_count):
        base = (
            f"pellets.time_slice.{time_slice}.pellet.{index}.path_geometry.first_point"
        )
        radius = _get(ods, f"{base}.r")
        if radius is None:
            continue
        phi = _get(ods, f"{base}.phi")
        if phi is None:
            continue
        try:
            location = (float(radius), float(phi))
        except (TypeError, ValueError):
            continue
        if np.isfinite(location).all():
            positions.append(location)
    return positions


#: Diagnostics whose channels may store a toroidal position, and how each is
#: drawn in the top view: (container, legend label, kind, style).  ``kind``
#: is ``points`` for a channel with a position, ``segments`` for one with a
#: line of sight (first and second point projected onto the midplane), and
#: ``rings`` for a toroidal loop (drawn as the circle at its radius).
#: ``(container, label, kind, style)``; the flux loop is the one family whose
#: ``position`` is a list of points, read at index 0.
_TOPVIEW_DIAGNOSTICS: tuple[tuple[str, str, str, dict], ...] = (
    ("magnetics.flux_loop", "Flux loops", "rings",
     {"color": palette(0), "lw": 0.6, "linestyle": ":"}),
    ("magnetics.b_field_pol_probe", "B-pol probes", "points",
     {"marker": "x", "markersize": 4, "color": palette(1)}),
    ("magnetics.b_field_tor_probe", "B-tor probes", "points",
     {"marker": "+", "markersize": 5, "color": palette(2)}),
    ("barometry.gauge", "Pressure gauges", "points",
     {"marker": "p", "markersize": 4, "color": palette(6)}),
    ("bolometer.channel", "Bolometer LOS", "segments",
     {"color": palette(8), "lw": 0.6}),
    ("spectrometer_uv.channel", "UV spectrometer LOS", "segments",
     {"color": palette(9), "lw": 0.8}),
)


_LISTED_POSITIONS = ("magnetics.flux_loop",)


def _toroidal_position(ods: Any, base: str) -> tuple[float, float] | None:
    """``(r, phi)`` stored under ``base``, the first point where the DD stores a list.

    A flux loop's ``position`` is an array of structures and is read at index
    0; every other family stores a single structure, so only the paths the
    Data Dictionary defines are probed.
    """
    prefix = f"{base}.0" if base.startswith(_LISTED_POSITIONS) and base.endswith(".position") else base
    radius = _get(ods, f"{prefix}.r")
    phi = _get(ods, f"{prefix}.phi")
    if radius is None or phi is None:
        return None
    try:
        return (float(np.asarray(radius, dtype=float).ravel()[0]),
                float(np.asarray(phi, dtype=float).ravel()[0]))
    except (IndexError, TypeError, ValueError):
        return None


def _ring_position(ods: Any, base: str) -> tuple[float, float | None] | None:
    """``(r, z)`` of a toroidal loop stored under ``base`` (``z`` ``None`` when absent).

    A flux loop is axisymmetric: its ``position`` (a list in the DD) gives the
    loop's radius and height and has no toroidal angle, so -- unlike
    :func:`_toroidal_position` -- no ``phi`` is required.
    """
    prefix = f"{base}.0" if base.startswith(_LISTED_POSITIONS) and base.endswith(".position") else base
    try:
        radius = float(np.asarray(_get(ods, f"{prefix}.r"), dtype=float).ravel()[0])
    except (IndexError, TypeError, ValueError):
        return None
    if not (np.isfinite(radius) and radius > 0):
        return None
    try:
        height = float(np.asarray(_get(ods, f"{prefix}.z"), dtype=float).ravel()[0])
    except (IndexError, TypeError, ValueError):
        height = None
    return radius, height if height is not None and np.isfinite(height) else None


def _topview_diagnostic_layers(ods: Any) -> list[GeometryLayer]:
    """Diagnostic channels with a stored toroidal position, projected to (x, y).

    Only what the ODS states: a channel whose position has no ``phi`` is not
    placed at an invented angle.  Each family is one legend entry.
    """
    layers: list[GeometryLayer] = []
    for container, label, kind, style in _TOPVIEW_DIAGNOSTICS:
        count = _count(ods, container)
        if not count:
            continue
        if kind == "segments":
            first_label = True
            for index in range(count):
                base = f"{container}.{index}.line_of_sight"
                first = _toroidal_position(ods, f"{base}.first_point")
                second = _toroidal_position(ods, f"{base}.second_point")
                if first is None or second is None:
                    continue
                layers.append(GeometryLayer(
                    r=[first[0] * np.cos(first[1]), second[0] * np.cos(second[1])],
                    z=[first[0] * np.sin(first[1]), second[0] * np.sin(second[1])],
                    kind="polyline", label=label if first_label else "", style=style,
                ))
                first_label = False
            continue
        if kind == "rings":
            first_label = True
            for index in range(count):
                position = _ring_position(ods, f"{container}.{index}.position")
                if position is None:
                    continue
                x, y = _ring(position[0])
                layers.append(GeometryLayer(r=x, z=y, kind="polyline",
                                            label=label if first_label else "", style=style))
                first_label = False
            continue
        xs, ys = [], []
        for index in range(count):
            position = _toroidal_position(ods, f"{container}.{index}.position")
            if position is None:
                continue
            xs.append(position[0] * np.cos(position[1]))
            ys.append(position[0] * np.sin(position[1]))
        if xs:
            layers.append(GeometryLayer(r=xs, z=ys, kind="points", label=label, style=style))
    from vaft.plot.machine_geometry import machine_geometry_registry, project_machine_geometry

    shared = machine_geometry_registry(ods, families=(
        "thomson_scattering", "charge_exchange", "langmuir_probes",
        "interferometer", "soft_x_rays",
    ))
    seen: set[str] = set()
    labels = {"thomson_scattering": "Thomson scattering", "charge_exchange": "Charge exchange",
              "langmuir_probes": "Langmuir probes", "interferometer": "Interferometer",
              "soft_x_rays": "Soft X-ray LOS"}
    for record in shared:
        layer = project_machine_geometry(record, "top")
        if layer is None:
            continue
        name = record.family
        layers.append(replace(layer, label=labels[name] if name not in seen else ""))
        seen.add(name)
    return layers


def _static_topview_scalar(value: Any) -> float | None:
    """A finite static coordinate; changing traces need an explicit time."""
    if value is None:
        return None
    samples = np.asarray(value, dtype=float).reshape(-1)
    return float(samples[0]) if samples.size and np.isfinite(samples).all() and np.all(samples == samples[0]) else None


def _build_machine_topview(
    ods: Any, *, time_slice: int = 0, **options: Any
) -> GeometryLayers:
    """Compose the machine and plasma extent with launcher and pellet geometry."""
    layers: list[GeometryLayer] = []
    # The machine boundary first: without it the top view has nothing to orient
    # against. These are limiter/first-wall radii, not the vacuum vessel: VEST's
    # wall description carries no vessel outline (type "multiple_units_no_vessel").
    wall_r, wall_label = _wall_radii(ods)
    if wall_r:
        for radius, label in (
            (max(wall_r), f"{wall_label} outboard"),
            (min(wall_r), f"{wall_label} inboard"),
        ):
            x, y = _ring(radius)
            layers.append(
                GeometryLayer(
                    r=x, z=y, kind="polyline", label=label,
                    style={"color": "feature:wall", "lw": 1.0},
                )
            )
    if _has(ods, "equilibrium") and not _exclude_crossshot_equilibrium(ods, options):
        try:
            layers.extend(_build_equilibrium_topview(ods, time_slice=time_slice).layers)
        except ValueError:
            pass
    # DD 3.41 stores LH positions as signals. A changing location needs a
    # selected time, so the timeless top view accepts only constant traces.
    for index in range(_count(ods, "lh_antennas.antenna")):
        base = f"lh_antennas.antenna.{index}.position"
        radius = _static_topview_scalar(_get(ods, f"{base}.r.data"))
        phi = _static_topview_scalar(_get(ods, f"{base}.phi.data"))
        if radius is not None and phi is not None:
            layers.append(GeometryLayer(
                r=[radius * np.cos(phi)], z=[radius * np.sin(phi)],
                kind="points", label=f"LH antenna {index}", style={"marker": "s"},
            ))
    configured = any(options.get(key) is not None for key in
                     ("geometry_data", "geometry_manifest", "geometry_families"))
    if not configured:
        layers.extend(_topview_diagnostic_layers(ods))
    families = ("ec_launchers", "nbi", "coils_non_axisymmetric") if not configured else (
        "thomson_scattering", "charge_exchange", "langmuir_probes",
        "interferometer", "soft_x_rays", "coils_non_axisymmetric", "ec_launchers", "nbi",
    )
    shared = _shared_machine_view(ods, "top", options, families)
    layers.extend(shared.layers)
    for index, (radius, phi) in enumerate(_pellet_positions(ods, time_slice)):
        layers.append(
            GeometryLayer(
                r=[radius * np.cos(phi)],
                z=[radius * np.sin(phi)],
                kind="points",
                label=f"Pellet {index}",
                style={"marker": "*", "color": palette(2)},
            )
        )
    if not layers:
        raise ValueError(
            "none of the top-view IDS (wall, equilibrium, lh_antennas, "
            "ec_launchers, pellets, or a diagnostic storing a toroidal position) "
            "are present"
        )
    return GeometryLayers(
        layers=tuple(layers),
        x_label="x [m]",
        y_label="y [m]",
        title=_machine_view_title("Machine Top View", shared),
    )


_NBI_TOPVIEW_GROUP = "nbi.unit.{i}.beamlets_group.{j}"
_NBI_TOPVIEW_READS = (
    "nbi.unit.{i}.name",
    *(f"{_NBI_TOPVIEW_GROUP}.{leaf}" for leaf in (
        "position.r", "position.phi", "tangency_radius", "direction",
    )),
    *_WALL_LIMITER_READS, *_WALL_VESSEL_READS,
)


def _build_nbi_topview(ods: Any, **options: Any) -> GeometryLayers:
    axis_length = options.get("axis_length")
    if axis_length is not None and (not np.isfinite(axis_length) or axis_length <= 0):
        raise ValueError("axis_length must be finite and positive")
    radii, wall_label = _wall_radii(ods)
    radii = [radius for radius in radii if np.isfinite(radius) and radius > 0]
    layers = []
    for radius in sorted({min(radii), max(radii)} if radii else ()):
        x, y = _ring(radius)
        layers.append(GeometryLayer(x, y, label=f"{wall_label} R={radius:.3g} m",
                                    style={"color": "feature:wall"}))
    found = False
    for unit in range(_count(ods, "nbi.unit")):
        name = _get(ods, f"nbi.unit.{unit}.name") or f"NBI unit {unit}"
        for group in range(_count(ods, f"nbi.unit.{unit}.beamlets_group")):
            base = _NBI_TOPVIEW_GROUP.format(i=unit, j=group)
            r, phi = (_get(ods, f"{base}.position.{x}") for x in ("r", "phi"))
            if r is None or phi is None or not np.isfinite([r, phi]).all() or r <= 0:
                continue
            found = True
            label = f"{name} group {group + 1}"
            radial = np.array([np.cos(phi), np.sin(phi)])
            source = r * radial
            color = palette(unit)
            layers.append(GeometryLayer([source[0]], [source[1]], kind="points",
                                        label=f"{label} source", style={"color": color}))
            tangency = _get(ods, f"{base}.tangency_radius")
            sense = _get(ods, f"{base}.direction")
            if tangency is None or not 0 <= tangency < r or sense not in (-1, 1):
                continue
            toroidal = np.array([-radial[1], radial[0]])
            to_tangent = np.sqrt(r**2 - tangency**2)
            direction = (-to_tangent * radial + sense * tangency * toroidal) / r
            outboard = max(radii, default=tangency)
            # Extend to the far wall crossing if a wall is provided.
            length = axis_length if axis_length is not None else (
                to_tangent + np.sqrt(max(0.0, outboard**2 - tangency**2))
            )
            end = source + length * direction
            layers.append(GeometryLayer([source[0], end[0]], [source[1], end[1]],
                                        label=f"{label} beam axis", style={"color": color}))
            if length >= to_tangent:
                closest = source + to_tangent * direction
                layers.append(GeometryLayer([closest[0]], [closest[1]], kind="points",
                                            label=f"{label} tangency", style={"color": color, "marker": "x"}))
    if not found:
        raise ValueError("NBI top view requires a mapped beamlet group source radius and angle")
    return GeometryLayers(tuple(layers), x_label="X [m]", y_label="Y [m]",
                          title=options.get("title") or "NBI Top View")


def _isolated_copy(ods: Any, roots: Sequence[str]) -> Any:
    """A private ODS holding deep copies of ``roots`` from ``ods``.

    Some builders hand the object to functions written with plain ``ods[...]``
    reads, which OMAS materialises: the caller's ODS would come
    back with nodes it never had, and a later availability check would see
    them.  Working on a copy of the IDS the plot declares keeps the input as
    it was -- which is also exactly what a converted native IMAS entry is,
    so the two paths agree.
    """
    import copy

    from omas import ODS

    convert = getattr(ods, "as_ods_for", None)
    if convert is not None:
        # Another data model that converts itself (an IMAS entry): the copy
        # is taken from its conversion of just these roots, which the entry
        # caches, so a profile on an IMAS input derives exactly as on an ODS.
        ods = convert(tuple(root for root in roots if _has(ods, root)))
    private = ODS(consistency_check=False)
    for root in roots:
        if _has(ods, root):
            private[root] = copy.deepcopy(ods[root])
    return private


#: What ``compute_null_ods`` reads with plain subscripts -- the roots the
#: vacuum-psi builder copies for it.  Narrower than the plot's ``ids`` (which
#: also declare what the onset finder needs loaded): the copy is protection
#: against materialising reads, not a loading declaration.
_NULL_FIELD_ROOTS = ("pf_active", "pf_passive", "wall", "equilibrium", "dataset_description")


def _vacuum_psi_time(ods: Any) -> float:
    """The instant a vacuum-flux map is drawn at when the caller gives none.

    The plasma onset when there is a plasma; on a vacuum shot (coils fired,
    no breakdown) the ohmic-coil onset, the moment the solenoid starts to
    drive.  Both come from the caller's ODS through the non-mutating readers.
    """
    from vaft.omas import find_breakdown_onset
    from vaft.omas.discharge_timing import oh_coil_onset

    try:
        return find_breakdown_onset(ods)
    except ValueError as no_plasma:
        ohmic = oh_coil_onset(ods)
        if ohmic is None or not ohmic.found:
            raise ValueError(
                f"no plasma onset ({no_plasma}) and no ohmic-coil onset to draw the vacuum flux at; "
                "pass time= explicitly"
            ) from no_plasma
        return float(ohmic.time)


def _build_vacuum_psi(
    ods: Any, *, time: float | None = None, units: str | None = None, **_: Any
) -> Field2D:
    """Vacuum poloidal flux from the PF coils, via the OMAS null-field helper.

    Stays on the polynomial-kernel path rather than the cached evaluator behind
    ``vacuum_field``.  Measured on the packaged shot: this plot draws on the
    equilibrium's own 129x129 grid, where the exact elliptic Green's functions
    cost 18 s against 5.8 s and their cached response matrices would be 591 MB.
    That trade pays for a slider and not for a single figure, which is what
    this plot is; the two agree on psi to 0.0002% at the 95th percentile
    either way.

    The Green's functions give full weber, whatever convention the stored
    equilibrium uses, so the map is labelled from ``"Wb"`` through the
    display policy (mWb by default; ``units=`` chooses, per-radian included).
    """
    from vaft.omas import compute_null_ods

    if time is None:
        time = _vacuum_psi_time(ods)
    # The null-field helper reads with plain subscripts; give it a private copy
    # of what it reads so the caller's ODS is left untouched.
    ods = _isolated_copy(ods, _NULL_FIELD_ROOTS)
    psi, r_grid, z_grid = compute_null_ods(ods, time)
    r_axis = np.asarray(r_grid)[0, :] if np.ndim(r_grid) == 2 else np.asarray(r_grid)
    z_axis = np.asarray(z_grid)[:, 0] if np.ndim(z_grid) == 2 else np.asarray(z_grid)
    values = np.asarray(psi, dtype=float)
    if values.shape != (z_axis.size, r_axis.size):
        values = values.T
    flux_display = resolve_display("Wb", unit=units, subject="equilibrium", data=values)
    return Field2D(
        r=r_axis,
        z=z_axis,
        values=values * flux_display.scale,
        value_label=f"Vacuum Poloidal Flux [{flux_display.unit}]",
        display=flux_display,
        filled=False,
        contour_levels=50,
        overlays=tuple(_wall_layers(ods)),
        title=f"Vacuum psi at t = {float(time) * 1e3:.1f} ms",
    )


@dataclass(frozen=True)
class VacuumField:
    """One quantity the vacuum map can draw, and how it is displayed.

    ``canonical_unit`` is empty for the decay index, which reaches the display
    policy through :data:`vaft.plot.display.DIMENSIONLESS_DISPLAY` instead.
    ``upper`` is the percentile the default contour levels stop at.  Confined
    to the limiter these fields are well behaved -- away from a null the map's
    maximum sits within about 30% of its 99th percentile -- so stopping there
    gives away little, and what falls outside saturates rather than vanishing.
    The decay index is the exception: it diverges wherever B_Z crosses zero,
    which happens inside the vessel, so it stops sooner.
    """

    name: str
    label: str
    canonical_unit: str
    subject: str = "vacuum"
    filled: bool = True
    upper: float = 99.0
    lower: float | None = None
    levels: int = 24

    @property
    def extend(self) -> str:
        """How the map saturates outside its levels -- see :class:`Field2D`."""
        if not self.filled:
            return "neither"
        return "max" if self.lower is not None else "both"


VACUUM_FIELDS: dict[str, VacuumField] = {
    field.name: field
    for field in (
        VacuumField("psi", "Vacuum Poloidal Flux", "Wb", subject="equilibrium",
                    filled=False, upper=100.0, levels=40),
        VacuumField("b_poloidal", "Poloidal Field |B_p|", "T", lower=0.0),
        # Signed and unbounded: it diverges wherever B_Z crosses zero, so the
        # levels come from a percentile and the stable band is marked with its
        # own contours rather than by the colour scale.
        VacuumField("decay_index", "Field Decay Index n", "", upper=95.0),
        VacuumField("e_toroidal", "Toroidal Electric Field |E_phi|", "V/m", lower=0.0),
        VacuumField("breakdown", "Breakdown Figure E_t B_t / B_p", "V/m", lower=0.0),
        # The threshold itself rather than a proxy for it, which costs a traced
        # connection length from every grid point -- seconds, against
        # milliseconds for the others.  Drawn with its own unit contour.
        VacuumField("lloyd_margin", "Lloyd Breakdown Margin", "", lower=0.0),
    )
}

#: What ``field=`` may name on the vacuum map.
VACUUM_FIELD_NAMES = tuple(VACUUM_FIELDS)

#: Where the decay index is passively stable for a rigid current ring.  Drawn
#: as two grey dashed contours beneath the filled map.  Shading the area
#: between them was tried and dropped: at the instants that matter the window
#: covers nearly the whole vessel, so filling it marks nothing, and the two
#: boundaries already say where it ends.
DECAY_INDEX_STABLE_BAND = (0.0, 1.5)

#: Where the Lloyd margin is exactly one: the drive the machine supplies equals
#: the threshold the fill pressure and the connection length ask for.  Drawn as
#: a single contour, because the interesting question about a margin map is
#: which side of this line a point is on.
LLOYD_MARGIN_THRESHOLD = (1.0,)


def _vacuum_map_time(ods: Any, time: float | None, time_index: int | None) -> float:
    """The instant a vacuum map is drawn at: an index, a time, or the default.

    ``time=`` is a continuous instant (the coil currents are interpolated to
    it); ``time_index=`` names a stored PF sample.  Given together they would
    compete, so the pair is refused.
    """
    if time_index is not None and time is not None:
        raise ValueError("vacuum maps take one of time=, time_index=; got time=, time_index=")
    if time_index is not None:
        base = _array(ods, "pf_active.time")
        if base is None or len(base) == 0:
            raise ValueError("pf_active.time is required to use time_index=")
        index = int(time_index)
        if not -len(base) <= index < len(base):
            raise ValueError(
                f"time_index={time_index} is outside the {len(base)} stored PF "
                "samples"
            )
        return float(np.asarray(base, dtype=float)[index])
    if time is not None:
        return float(time)
    return _vacuum_psi_time(ods)


def _limiter_interior(ods: Any, r_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray | None:
    """Which ``(R, Z)`` grid points lie inside the limiter, or ``None``.

    A vacuum map's extremes are the coils and the vessel conductors it is
    computed from: on VEST several hundred filaments sit inside the limiter's
    bounding box, and a grid point landing on one reads that filament's own
    singular field.  Not one of them lies inside the limiter outline itself,
    so the plasma-facing region is exactly the part of the map that means
    anything -- and once it is the only part drawn, the contour levels
    describe the field a discharge would see instead of a handful of
    conductors.
    """
    from matplotlib.path import Path as _Path

    layers = _wall_layers(ods)
    if not layers:
        return None
    mesh_r, mesh_z = np.meshgrid(r_axis, z_axis, indexing="ij")
    points = np.column_stack([mesh_r.ravel(), mesh_z.ravel()])
    inside = np.zeros(points.shape[0], dtype=bool)
    for layer in layers:
        outline = np.column_stack([np.asarray(layer.r, dtype=float),
                                   np.asarray(layer.z, dtype=float)])
        if outline.shape[0] >= 3:
            inside |= _Path(outline).contains_points(points)
    return inside.reshape(mesh_r.shape) if inside.any() else None


def _vacuum_levels(values: np.ndarray, field: VacuumField) -> np.ndarray | int:
    """Contour levels spanning what the map actually holds.

    ``lower=0`` pins a magnitude's scale to zero, so a null reads as a null
    rather than as the bottom of whatever range this instant happens to have.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return field.levels
    high = float(np.percentile(finite, field.upper))
    low = float(field.lower) if field.lower is not None else float(
        np.percentile(finite, 100.0 - field.upper)
    )
    if not high > low:
        return field.levels
    return np.linspace(low, high, field.levels)


def _build_vacuum_field(
    ods: Any,
    *,
    field: str = "psi",
    time: float | None = None,
    time_index: int | None = None,
    resolution: int = 65,
    units: str | None = None,
    p_Pa: float | None = None,
    ec_frequency_Hz: float | None = None,
    **_: Any,
) -> Field2D:
    """One quantity of the vacuum field on the poloidal plane, at one instant.

    Flux, poloidal field strength, the decay index and the breakdown figure of
    merit are four readings of a single evaluation
    (:func:`vaft.omas.process_wrapper.compute_vacuum_field_map`), so they
    always describe the same field.  The grid's response to the coils and the
    vessel is cached, which is what makes ``time_index=`` usable as a slider.
    """
    from vaft.formula.equilibrium import (
        decay_index_from_bz,
        poloidal_field_magnitude,
        toroidal_electric_field,
    )
    from vaft.omas.process_wrapper import compute_vacuum_field_map

    if field not in VACUUM_FIELDS:
        raise ValueError(
            f"unknown vacuum field {field!r}; expected one of "
            f"{', '.join(VACUUM_FIELD_NAMES)}"
        )
    spec = VACUUM_FIELDS[field]
    # Resolve the instant against the caller's whole ODS: the default is the
    # breakdown onset, which is read from the magnetics the copy below drops.
    instant = _vacuum_map_time(ods, time, time_index)
    # The evaluator solves the vessel currents when they are absent; give it a
    # private copy so the caller's ODS is left as it was found.
    # `barometry` rides along for field='lloyd_margin', which reads the fill
    # pressure the threshold is evaluated at.
    ods = _isolated_copy(ods, (*_NULL_FIELD_ROOTS, "tf", "barometry"))
    result = compute_vacuum_field_map(ods, time=instant, resolution=int(resolution))

    r_axis, z_axis = result["r"], result["z"]
    mesh_r = r_axis[:, None]
    if field == "psi":
        values = result["psi"]
    elif field == "b_poloidal":
        values = poloidal_field_magnitude(result["b_r"], result["b_z"])
    elif field == "decay_index":
        # Along R, which is axis 0 of an (R, Z) map.
        values = decay_index_from_bz(r_axis, result["b_z"], axis=0)
    elif field == "e_toroidal":
        # The magnitude, as everything downstream of it takes: an avalanche runs
        # in whichever direction the field points.
        values = np.abs(toroidal_electric_field(mesh_r, result["dpsi_dt"]))
    elif field == "lloyd_margin":
        from vaft.formula.startup import breakdown_margin, lloyd_breakdown_field
        from vaft.omas.process_wrapper import compute_connection_length_map_ods

        traced = compute_connection_length_map_ods(
            ods, time=result["time"], resolution=int(resolution)
        )
        pressure = (
            float(p_Pa) if p_Pa is not None else _prefill_pressure(ods, result["time"])
        )
        e_toroidal = np.abs(toroidal_electric_field(mesh_r, result["dpsi_dt"]))
        with warnings.catch_warnings():
            # Below A p L = 1 the threshold does not exist and the kernel says so
            # once per call; on a map that is a region, not an incident.
            warnings.simplefilter("ignore", RuntimeWarning)
            threshold = lloyd_breakdown_field(pressure, traced["length_m"])
        values = breakdown_margin(e_toroidal, threshold)
    else:
        e_toroidal = toroidal_electric_field(mesh_r, result["dpsi_dt"])
        b_toroidal = _vacuum_b_toroidal(ods, result["time"], mesh_r)
        b_poloidal = poloidal_field_magnitude(result["b_r"], result["b_z"])
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.abs(e_toroidal) * np.abs(b_toroidal) / b_poloidal
        values = np.where(np.isfinite(values), values, np.nan)

    interior = _limiter_interior(ods, r_axis, z_axis)
    if interior is not None:
        # Masked here rather than through Field2D.region, so the stable-band
        # contours are confined too: outside the vessel the decay index is the
        # coils' own field and its zero crossings are not a stability boundary.
        values = np.where(interior, values, np.nan)

    display = resolve_display(
        spec.canonical_unit, unit=units, subject=spec.subject,
        quantity=field if not spec.canonical_unit else None, data=values,
    )
    scaled = values * display.scale
    bracket = f" [{display.unit}]" if display.unit else ""
    overlays = list(_wall_layers(ods))
    frequency = _ec_frequency_option({"ec_frequency_Hz": ec_frequency_Hz}, None)
    if frequency is not None:
        overlays.extend(_ecr_layers(ods, result["time"], frequency, z_axis))
    return Field2D(
        # Field2D is laid out (len(z), len(r)); the evaluator answers (R, Z).
        r=r_axis,
        z=z_axis,
        values=scaled.T,
        value_label=f"{spec.label}{bracket}",
        display=display,
        filled=spec.filled,
        contour_levels=_vacuum_levels(scaled.T, spec),
        secondary_levels=_vacuum_secondary_levels(field),
        extend=spec.extend,
        overlays=tuple(overlays),
        title=f"{spec.label} at t = {result['time'] * 1e3:.1f} ms (vacuum)",
    )


def _ecr_layers(ods: Any, time: float, frequency: float, z_axis: np.ndarray) -> list[GeometryLayer]:
    """The electron-cyclotron resonance at ``time``: a vertical line at ``R_ECR``.

    ``R_ECR = |R_0 B_0| / B_ECR(f)`` from ``tf.b_field_tor_vacuum_r`` at the
    stored sample nearest ``time`` (matched by time: the TF product has its own
    time base).  Nothing is drawn while the toroidal field is off.
    """
    from vaft.formula.startup import electron_cyclotron_resonance_radius

    product = _array(ods, "tf.b_field_tor_vacuum_r.data")
    base = _tf_product_time(ods, product)
    if product is None or base is None or len(product) == 0:
        raise ValueError(
            "tf.b_field_tor_vacuum_r is required for ec_frequency_Hz=; without the "
            "toroidal field there is no electron-cyclotron resonance"
        )
    index = int(np.argmin(np.abs(np.asarray(base, dtype=float) - float(time))))
    value = float(np.asarray(product, dtype=float)[index])
    if not np.isfinite(value):
        return []
    radius = float(electron_cyclotron_resonance_radius(value, frequency))
    if not radius > 0.0:
        return []
    low, high = float(np.min(z_axis)), float(np.max(z_axis))
    label = f"{frequency / 1e9:g} GHz ECR (R = {radius:.3f} m)"
    layers = [GeometryLayer(
        r=np.array([radius, radius]), z=np.array([low, high]), kind="polyline", label=label,
        style={"linestyle": "-.", "linewidth": 1.4, "color": "emphasis:alert"},
    )]
    if high > low:
        # A map draws no legend for its overlays, so the line names itself.
        layers.append(GeometryLayer(
            r=[radius], z=[low + 0.5 * (high - low)], kind="text",
            label=f"{frequency / 1e9:g} GHz ECR",
            style={"color": "emphasis:alert", "fontsize": "x-small", "ha": "right", "rotation": 90,
                   "xytext": (-2, 0), "textcoords": "offset points"},
        ))
    return layers


def _vacuum_secondary_levels(field: str) -> tuple[float, ...] | None:
    """The reference contours drawn beneath a vacuum map, if it has any.

    Two quantities on this map are read against a line rather than against the
    colourbar: the decay index against the band a rigid ring is stable in, and
    the Lloyd margin against one.
    """
    if field == "decay_index":
        return DECAY_INDEX_STABLE_BAND
    if field == "lloyd_margin":
        return LLOYD_MARGIN_THRESHOLD
    return None


def _prefill_pressure(ods: Any, before: float) -> float:
    """The fill pressure a breakdown saw, in pascal: one definition, in ``vaft.omas``."""
    from vaft.omas.process_wrapper import compute_prefill_pressure_ods

    try:
        return compute_prefill_pressure_ods(ods, before=before)
    except ValueError as error:
        raise ValueError(f"field='lloyd_margin': {error}") from None


#: Where the time base of ``tf.b_field_tor_vacuum_r`` is stored: its own node,
#: or the IDS time base of a homogeneous-time ``tf``.  One order for every
#: reader, shared with ``vaft.omas.process_wrapper._vacuum_toroidal_product``:
#: ``breakdown`` read only the first and ``lloyd_margin`` only the second, so
#: each failed on an input the other drew (cold review plot F6).
TF_PRODUCT_TIME_PATHS = ("tf.b_field_tor_vacuum_r.time", "tf.time")


def _tf_product_time(ods: Any, product: Any) -> np.ndarray | None:
    """The time base of the TF vacuum product: the first stored one of its length."""
    if product is None:
        return None
    for path in TF_PRODUCT_TIME_PATHS:
        base = _array(ods, path)
        if base is not None and len(base) == len(product):
            return base
    return None


def _vacuum_b_toroidal(ods: Any, time: float, mesh_r: np.ndarray) -> np.ndarray:
    """``B_phi = R_0 B_0 / R`` at ``time``, from the TF vacuum field product."""
    product = _array(ods, "tf.b_field_tor_vacuum_r.data")
    base = _tf_product_time(ods, product)
    if product is None or base is None or len(product) == 0:
        raise ValueError(
            "tf.b_field_tor_vacuum_r is required for field='breakdown'; without "
            "the toroidal field there is no breakdown figure of merit"
        )
    index = int(np.argmin(np.abs(np.asarray(base, dtype=float) - float(time))))
    return float(np.asarray(product, dtype=float)[index]) / mesh_r


# ---------------------------------------------------------------------------
# Startup views: the vacuum proxies against time, and a radial
# cut of the vacuum map along the midplane.  Both read the vaft.omas startup
# helpers, which are themselves readings of the cached vacuum evaluators, so
# they agree with vacuum_field by construction.
# ---------------------------------------------------------------------------

#: Where the decay-index panel is clipped: it diverges wherever B_Z crosses
#: zero, and the donor VFIT figure reads it inside [-3, 3].
STARTUP_DECAY_INDEX_LIMITS = (-3.0, 3.0)

#: The roots a startup builder hands the vacuum evaluators on a private copy:
#: they solve and store the vessel currents, which must not land in the
#: caller's ODS.  ``barometry`` rides along for the Lloyd margin.
_STARTUP_ROOTS = (*_NULL_FIELD_ROOTS, "tf", "barometry")


def _startup_window(ods: Any) -> tuple[float, float] | None:
    """OH-coil onset to plasma-current peak: the stretch a startup is read over.

    ``None`` when either end is not found; nothing is assumed in its place.
    """
    from vaft.omas.discharge_timing import oh_coil_onset
    from vaft.omas.plasma_features import ip_peak

    try:
        ohmic = oh_coil_onset(ods)
        peak = ip_peak(ods)
    except Exception:  # noqa: BLE001 - a missing signal means no default window
        return None
    if ohmic is None or not ohmic.found or not peak.found:
        return None
    start, stop = float(ohmic.time), float(peak.time)
    return (start, stop) if stop > start else None


def _breakdown_onset_or_none(ods: Any) -> float | None:
    """The breakdown onset, or ``None`` on a shot without one."""
    from vaft.omas import find_breakdown_onset

    try:
        onset = float(find_breakdown_onset(ods))
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return onset if np.isfinite(onset) else None


def _rz_option(options: Mapping[str, Any]) -> tuple[float, float]:
    """``rz=``: the ``(R, Z)`` observation point in metres."""
    rz = options.get("rz")
    if rz is None:
        return (0.4, 0.0)
    try:
        r0, z0 = (float(value) for value in rz)
    except (TypeError, ValueError):
        raise ValueError(f"rz must be an (R, Z) pair in metres; got {rz!r}") from None
    if not (np.isfinite(r0) and np.isfinite(z0)) or r0 <= 0.0:
        raise ValueError(f"rz must be a finite (R > 0, Z) pair in metres; got {rz!r}")
    return r0, z0


def _range_option(options: Mapping[str, Any], name: str) -> tuple[float, float] | None:
    """A ``(start, stop)`` option, validated, or ``None``."""
    value = options.get(name)
    if value is None:
        return None
    try:
        start, stop = (float(item) for item in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (start, stop) pair; got {value!r}") from None
    if not stop > start:
        raise ValueError(f"{name} must have stop > start; got {value!r}")
    return start, stop


def _vertical_marker(x: float, y_span: tuple[float, float], label: str, style: Mapping[str, Any]) -> Series:
    """A vertical line at ``x`` spanning ``y_span``: a marker any renderer draws."""
    return Series(x=np.array([x, x]), y=np.array(y_span, dtype=float), label=label, style=dict(style))


def _horizontal_marker(y: float, x_span: tuple[float, float], label: str, style: Mapping[str, Any]) -> Series:
    """A horizontal reference line at ``y`` across ``x_span``."""
    return Series(x=np.array(x_span, dtype=float), y=np.array([y, y]), label=label, style=dict(style))


def _finite_span(arrays: Iterable[np.ndarray]) -> tuple[float, float] | None:
    """The finite ``(min, max)`` over ``arrays``, widened when it is a point."""
    values = [np.asarray(a, dtype=float) for a in arrays]
    finite = np.concatenate([v[np.isfinite(v)] for v in values]) if values else np.array([])
    if finite.size == 0:
        return None
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        low, high = low - 1.0, high + 1.0
    return low, high


#: The three proxies of ``startup_proxies_time``: result key, label, canonical
#: unit, the taxonomy quantity a dimensionless one is displayed by.
_STARTUP_PROXY_PANELS = (
    ("b_z", "Vertical field B_Z", "T", None),
    ("v_loop", "Loop voltage", "V", None),
    ("decay_index", "Decay index n", "", "decay_index"),
)


def _build_startup_proxies_time(entries: Sequence[tuple[str, Any]], **options: Any) -> Panels:
    """B_Z, V_loop and the decay index at ``rz=`` against time, one trace per entry.

    Each entry is evaluated on its own private copy
    (:func:`vaft.omas.compute_startup_proxies_ods`), so several shots overlay
    on shared axes with their breakdown onsets marked in their own colours.
    The default window runs from the first entry's OH-coil onset to its
    plasma-current peak.
    """
    from vaft.omas.process_wrapper import compute_startup_proxies_ods

    rz = _rz_option(options)
    window = _range_option(options, "time_range")
    if window is None:
        window = _startup_window(entries[0][1])
    markers = bool(options.get("markers", True))
    several = len(entries) > 1

    evaluated = []
    for position, (label, ods) in enumerate(entries):
        onset = _breakdown_onset_or_none(ods) if markers else None
        private = _isolated_copy(ods, _STARTUP_ROOTS)
        proxies = compute_startup_proxies_ods(private, rz=rz)
        evaluated.append((position, str(label), proxies, onset))

    panels: list[LineSeries] = []
    for row, (key, heading, unit, quantity) in enumerate(_STARTUP_PROXY_PANELS):
        raw = [np.asarray(proxies[key], dtype=float) for _, _, proxies, _ in evaluated]
        display = resolve_display(unit, subject="vacuum", quantity=quantity, data=np.concatenate(raw))
        series: list[Series] = []
        spans = []
        for (position, label, proxies, _onset), values in zip(evaluated, raw):
            time = np.asarray(proxies["time"], dtype=float)
            keep = np.ones(time.shape, dtype=bool) if window is None else (
                (time >= window[0]) & (time <= window[1])
            )
            y = values[keep] * display.scale
            if key == "decay_index":
                y = np.where((y >= STARTUP_DECAY_INDEX_LIMITS[0]) & (y <= STARTUP_DECAY_INDEX_LIMITS[1]), y, np.nan)
            style = {"color": palette(position)} if several else {}
            series.append(Series(x=time[keep], y=y, label=label, entry=label, style=style))
            spans.append(y)
        x_span = _finite_span([s.x for s in series])
        y_span = (
            STARTUP_DECAY_INDEX_LIMITS if key == "decay_index" else _finite_span(spans)
        )
        if key == "decay_index" and x_span is not None:
            for level, text in zip(DECAY_INDEX_STABLE_BAND, ("stable band 0 < n < 1.5", "")):
                series.append(_horizontal_marker(
                    level, x_span, text, {"linestyle": ":", "lw": 0.9, "color": "emphasis:low"},
                ))
        if markers and y_span is not None:
            for position, label, _proxies, onset in evaluated:
                if onset is None or (window is not None and not window[0] <= onset <= window[1]):
                    continue
                text = (f"breakdown {label}" if several else "breakdown onset") if row == 0 else ""
                series.append(_vertical_marker(
                    onset, y_span, text,
                    {"linestyle": "--", "lw": 1.0,
                     "color": palette(position) if several else "emphasis:strong"},
                ))
        bracket = f" [{display.unit}]" if display.unit else ""
        panels.append(LineSeries(
            series=tuple(series),
            x_label="Time", x_unit="s",
            y_label=heading, y_unit=display.unit,
            title=f"{heading}{bracket}",
            x_limits=window,
            y_limits=STARTUP_DECAY_INDEX_LIMITS if key == "decay_index" else None,
            display=display,
        ))
    shot = _entry_shot(entries)
    heading = f"Startup proxies at R = {rz[0]:.2f} m, Z = {rz[1]:.2f} m (vacuum)"
    return Panels(
        models=tuple(panels),
        ncols=1,
        share_x=True,
        suptitle=options.get("title", f"{heading} #{shot}" if shot else heading),
    )


#: What ``vacuum_field_midplane`` may draw: result key, label, canonical unit,
#: the taxonomy quantity a dimensionless one is displayed by, and whether it
#: needs the (seconds-long) connection-length trace.
VACUUM_MIDPLANE_FIELDS: dict[str, tuple[str, str, str, str | None, bool]] = {
    "v_loop": ("v_loop", "Loop voltage V_loop", "V", None, False),
    "b_z": ("b_z", "Vertical field B_Z", "T", None, False),
    "breakdown": ("breakdown_figure", "Breakdown figure E_t B_t / B_p", "V/m", None, False),
    "lloyd_margin": ("lloyd_margin", "Lloyd breakdown margin", "", "lloyd_margin", True),
    "connection_length": ("connection_length_m", "Connection length L", "m", None, True),
}

#: The ``field=`` vocabulary of the midplane cut, in offer order.
VACUUM_MIDPLANE_FIELD_NAMES = tuple(VACUUM_MIDPLANE_FIELDS)


def _ec_frequency_option(options: Mapping[str, Any], default: float | None) -> float | None:
    """``ec_frequency_Hz=``: a positive frequency, or ``None`` for no resonance."""
    value = options.get("ec_frequency_Hz", default)
    if value is None:
        return None
    frequency = float(value)
    if not np.isfinite(frequency) or frequency <= 0.0:
        raise ValueError(f"ec_frequency_Hz must be a positive frequency in Hz or None; got {value!r}")
    return frequency


def _build_vacuum_field_midplane(ods: Any, **options: Any) -> LineSeries:
    """One vacuum startup quantity along the Z = 0 row of the vacuum map.

    A reading of :func:`vaft.omas.compute_vacuum_midplane_profiles_ods` at
    ``time=``/``time_index=`` (default: the breakdown onset, as
    ``vacuum_field``).  The breakdown figure carries the empirical Ohmic and
    ECH-assisted thresholds, the margin its unit line, and every field the
    electron-cyclotron resonance radius when ``ec_frequency_Hz`` is set.
    Points outside the limiter are blank, as on the map.
    """
    from vaft.formula.startup import (
        LLOYD_FIGURE_OF_MERIT_ECH_V_PER_M,
        LLOYD_FIGURE_OF_MERIT_OHMIC_V_PER_M,
    )
    from vaft.omas.process_wrapper import EC_FREQUENCY_VEST_HZ, compute_vacuum_midplane_profiles_ods

    field = options.get("field") or "v_loop"
    if field not in VACUUM_MIDPLANE_FIELDS:
        raise ValueError(
            f"unknown midplane field {field!r}; expected one of {', '.join(VACUUM_MIDPLANE_FIELD_NAMES)}"
        )
    key, heading, unit, quantity, traced = VACUUM_MIDPLANE_FIELDS[field]
    frequency = _ec_frequency_option(options, EC_FREQUENCY_VEST_HZ)
    instant = _vacuum_map_time(ods, options.get("time"), options.get("time_index"))
    private = _isolated_copy(ods, _STARTUP_ROOTS)
    kwargs: dict[str, Any] = {
        "time": instant,
        "resolution": int(options.get("resolution", 65)),
        "trace_connection_length": traced,
    }
    if options.get("p_Pa") is not None:
        kwargs["p_Pa"] = float(options["p_Pa"])
    if frequency is not None:
        kwargs["ec_frequency_Hz"] = frequency
    if options.get("dphi_deg") is not None:
        kwargs["dphi_deg"] = float(options["dphi_deg"])
    if options.get("max_length_m") is not None:
        kwargs["max_length_m"] = float(options["max_length_m"])
    if field in ("breakdown", "lloyd_margin", "connection_length") and not _has(
        private, "tf.b_field_tor_vacuum_r.data"
    ):
        raise ValueError(
            f"tf.b_field_tor_vacuum_r is required for field={field!r}; without the "
            "toroidal field there is no field-line pitch"
        )
    if field == "lloyd_margin" and options.get("p_Pa") is None and not _has(
        private, "barometry.gauge.0.pressure.data"
    ):
        raise ValueError(
            "barometry.gauge.0.pressure (or p_Pa=) is required for field='lloyd_margin'; "
            "without a fill pressure there is no Townsend threshold"
        )
    profile = compute_vacuum_midplane_profiles_ods(private, **kwargs)

    r = np.asarray(profile["r"], dtype=float)
    values = np.asarray(profile[key], dtype=float)
    display = resolve_display(unit, unit=options.get("yunit"), subject="vacuum", quantity=quantity, data=values)
    y = values * display.scale
    series: list[Series] = [Series(x=r, y=y, label=heading)]
    x_span = (float(r.min()), float(r.max()))
    references: list[float] = []
    if field == "breakdown":
        for level, text in (
            (LLOYD_FIGURE_OF_MERIT_OHMIC_V_PER_M, "Ohmic threshold"),
            (LLOYD_FIGURE_OF_MERIT_ECH_V_PER_M, "ECH-assisted threshold"),
        ):
            scaled = level * display.scale
            references.append(scaled)
            series.append(_horizontal_marker(
                scaled, x_span, f"{text} ({level:g} V/m)",
                {"linestyle": "--" if level == LLOYD_FIGURE_OF_MERIT_OHMIC_V_PER_M else ":",
                 "lw": 1.0, "color": "emphasis:strong"},
            ))
    elif field == "lloyd_margin":
        references.append(1.0)
        series.append(_horizontal_marker(
            1.0, x_span, "margin = 1", {"linestyle": "--", "lw": 1.0, "color": "emphasis:strong"},
        ))
    r_ecr = float(profile["r_ecr"])
    log_y = bool(options.get("log_y", field in ("breakdown", "connection_length")))
    if frequency is not None and np.isfinite(r_ecr) and x_span[0] <= r_ecr <= x_span[1]:
        finite = y[np.isfinite(y) & ((y > 0) if log_y else True)]
        span = _finite_span([finite, np.asarray(references)])
        if span is not None:
            series.append(_vertical_marker(
                r_ecr, span, f"{frequency / 1e9:g} GHz ECR (R = {r_ecr:.3f} m)",
                {"linestyle": "-.", "lw": 1.2, "color": "emphasis:alert"},
            ))
    bracket = f" [{display.unit}]" if display.unit else ""
    detail = f", p = {profile['p_Pa'] * 1e3:.2f} mPa" if field == "lloyd_margin" else ""
    title = (
        f"{heading}{bracket} at Z = {profile['z']:.2f} m, "
        f"t = {profile['time'] * 1e3:.1f} ms{detail} (vacuum)"
    )
    return LineSeries(
        series=tuple(series),
        x_label="R", x_unit="m",
        y_label=heading, y_unit=display.unit,
        title=options.get("title", title),
        x_limits=options.get("x_limits"),
        log_y=log_y,
        display=display,
    )


def _core_profile_slice_at(ods: Any, time_slice: int) -> int:
    """The ``core_profiles.profiles_1d`` index stored at equilibrium slice ``time_slice``'s time.

    Matched by time: the two IDS keep their own time bases (a handful of
    Thomson fits beside tens of reconstructions), so equal indices are not
    equal instants.  The nearest profile is refused when it lies further away
    than half the coarser of the two slice spacings, i.e. when it belongs to
    another equilibrium slice or to none.  Only where ``core_profiles``
    stores no time at all is the index used, and that is said.
    """
    count = _count(ods, "core_profiles.profiles_1d")
    if not count:
        raise ValueError("core_profiles.profiles_1d is required to map a core profile")
    profile_times = slice_times(ods, "core_profiles.profiles_1d")
    equilibrium_times = slice_times(ods, "equilibrium.time_slice")
    instant = equilibrium_times[time_slice] if 0 <= time_slice < equilibrium_times.size else np.nan
    stored = np.flatnonzero(np.isfinite(profile_times))
    if stored.size == 0 or not np.isfinite(instant):
        if time_slice >= count:
            raise ValueError(
                f"core_profiles.profiles_1d stores no time and has no element {time_slice}; "
                "the profile of this equilibrium slice cannot be identified"
            )
        warnings.warn(
            "core_profiles.profiles_1d or the equilibrium slice stores no time; pairing "
            f"profiles_1d[{time_slice}] with equilibrium.time_slice[{time_slice}] by index",
            UserWarning,
            stacklevel=3,
        )
        return int(time_slice)
    nearest = int(stored[int(np.argmin(np.abs(profile_times[stored] - instant)))])
    spacings = [
        float(np.median(steps))
        for steps in (
            np.diff(np.sort(times[np.isfinite(times)]))
            for times in (profile_times, equilibrium_times)
        )
        if steps.size and np.median(steps) > 0.0
    ]
    distance = abs(float(profile_times[nearest]) - float(instant))
    if spacings and distance > 0.5 * max(spacings):
        raise ValueError(
            f"no core_profiles slice is stored at equilibrium slice {time_slice} "
            f"(t = {instant:g} s): the nearest, profiles_1d[{nearest}], is at "
            f"t = {profile_times[nearest]:g} s, more than half a slice spacing "
            f"({0.5 * max(spacings):g} s) away"
        )
    return nearest


def _equilibrium_slice_at_core_profile(ods: Any, profile_slice: int) -> int | None:
    """The ``equilibrium.time_slice`` index stored at ``core_profiles.profiles_1d[profile_slice]``'s time.

    The mirror of :func:`_core_profile_slice_at`, under the same rule: matched
    by time, refused (``None``) when the nearest slice lies further away than
    half the coarser of the two slice spacings, or when either side stores no
    time -- an index is never taken for an instant here.
    """
    profile_times = slice_times(ods, "core_profiles.profiles_1d")
    equilibrium_times = slice_times(ods, "equilibrium.time_slice")
    instant = profile_times[profile_slice] if 0 <= profile_slice < profile_times.size else np.nan
    stored = np.flatnonzero(np.isfinite(equilibrium_times))
    if stored.size == 0 or not np.isfinite(instant):
        return None
    nearest = int(stored[int(np.argmin(np.abs(equilibrium_times[stored] - instant)))])
    spacings = [
        float(np.median(steps))
        for steps in (
            np.diff(np.sort(times[np.isfinite(times)]))
            for times in (profile_times, equilibrium_times)
        )
        if steps.size and np.median(steps) > 0.0
    ]
    if spacings and abs(float(equilibrium_times[nearest]) - float(instant)) > 0.5 * max(spacings):
        return None
    return nearest


#: How far outside [0, 1] a core profile's ``grid.psi`` may normalise against
#: its equilibrium and still be read as psi_N (rounding at the axis and edge).
_GRID_PSI_NORM_TOLERANCE = 0.02


def _core_profile_psi_norm(ods: Any, profile_slice: int, size: int) -> np.ndarray | None:
    """psi_N of ``core_profiles.profiles_1d[profile_slice]`` from its ``grid.psi``.

    Normalised by ``psi_axis``/``psi_boundary`` of the equilibrium slice stored
    at the profile's time (:func:`_equilibrium_slice_at_core_profile`), else by
    the ends of that slice's ``profiles_1d.psi``.  ``None`` -- the caller then
    draws a sample index under that name -- when there is no ``grid.psi`` of
    the profile's length or no equilibrium at its time.  A ``grid.psi`` that
    normalises off [0, 1] is in another convention (a ``grid.psi`` in Wb/rad
    against an equilibrium in Wb, a factor 2*pi apart) or belongs to another
    equilibrium; it is refused with a warning, never drawn as psi_N.
    """
    grid_psi = _array(ods, f"core_profiles.profiles_1d.{profile_slice}.grid.psi")
    if grid_psi is None or grid_psi.size != size or not np.all(np.isfinite(grid_psi)):
        return None
    eq_slice = _equilibrium_slice_at_core_profile(ods, int(profile_slice))
    if eq_slice is None:
        return None
    base = f"equilibrium.time_slice.{eq_slice}"
    psi_axis = _get(ods, f"{base}.global_quantities.psi_axis")
    psi_boundary = _get(ods, f"{base}.global_quantities.psi_boundary")
    if psi_axis is None or psi_boundary is None:
        psi_1d = _array(ods, f"{base}.profiles_1d.psi")
        if psi_1d is None or psi_1d.size < 2:
            return None
        psi_axis, psi_boundary = float(psi_1d[0]), float(psi_1d[-1])
    span = float(psi_boundary) - float(psi_axis)
    if span == 0.0 or not np.isfinite(span):
        return None
    psi_norm = (grid_psi - float(psi_axis)) / span
    if psi_norm.min() < -_GRID_PSI_NORM_TOLERANCE or psi_norm.max() > 1.0 + _GRID_PSI_NORM_TOLERANCE:
        warnings.warn(
            f"core_profiles.profiles_1d.{profile_slice}.grid.psi normalises to "
            f"[{psi_norm.min():.3g}, {psi_norm.max():.3g}] against {base} "
            f"(psi_axis = {float(psi_axis):g}, psi_boundary = {float(psi_boundary):g}), "
            "not [0, 1]; it is not drawn as psi_N",
            UserWarning,
            stacklevel=4,
        )
        return None
    return psi_norm


def _rho_tor_of_psi_norm(ods: Any, time_slice: int) -> tuple[np.ndarray, np.ndarray]:
    """``(psi_N, rho_tor_norm)`` of one equilibrium slice, as an interpolation table.

    :func:`vaft.process.profile.equilibrium_rho_tor_norm_table`, the one
    resolver the views and analysis share: the stored
    coordinate when it is authentic, else the one integrated from ``q``; the
    ``sqrt(psi_N)`` proxy is refused.  Its ``CoordinateUnavailableError`` is a
    ``ValueError``.
    """
    from vaft.process.profile import equilibrium_rho_tor_norm_table

    return equilibrium_rho_tor_norm_table(ods, int(time_slice))


def _build_core_profile_field(
    ods: Any, *, quantity: str, time_slice: int = 0, **_: Any
) -> Field2D:
    """Map a 1D core profile onto the poloidal plane using the equilibrium psi."""
    grid_r = _array(ods, f"equilibrium.time_slice.{time_slice}.profiles_2d.0.grid.dim1")
    grid_z = _array(ods, f"equilibrium.time_slice.{time_slice}.profiles_2d.0.grid.dim2")
    psi_2d = _array(ods, f"equilibrium.time_slice.{time_slice}.profiles_2d.0.psi")
    if grid_r is None or grid_z is None or psi_2d is None:
        raise ValueError(
            f"equilibrium.time_slice.{time_slice}.profiles_2d.0 is required to map a "
            "core profile onto the poloidal plane"
        )
    psi_axis = _get(
        ods, f"equilibrium.time_slice.{time_slice}.global_quantities.psi_axis"
    )
    psi_boundary = _get(
        ods, f"equilibrium.time_slice.{time_slice}.global_quantities.psi_boundary"
    )
    # time_slice= names the EQUILIBRIUM slice; the profile mapped onto it is
    # the core_profiles slice stored at that instant, never the one that
    # happens to share its index (cold review plot F5).
    profile_slice = _core_profile_slice_at(ods, int(time_slice))
    profile = _array(
        ods, f"core_profiles.profiles_1d.{profile_slice}.electrons.{quantity}"
    )
    rho = _array(ods, f"core_profiles.profiles_1d.{profile_slice}.grid.rho_tor_norm")
    if profile is None or rho is None:
        raise ValueError(
            f"core_profiles.profiles_1d.{profile_slice}.electrons.{quantity} and its "
            "rho_tor_norm grid are required"
        )
    if psi_axis is None or psi_boundary is None:
        # The profile's own ends, so the 2-D psi_N and the rho_tor table below
        # share one normalisation; the grid's extrema lie beyond the separatrix.
        psi_1d = _array(ods, f"equilibrium.time_slice.{time_slice}.profiles_1d.psi")
        if psi_1d is None or psi_1d.size < 2:
            raise ValueError(
                f"equilibrium.time_slice.{time_slice} has neither global_quantities "
                "psi_axis/psi_boundary nor profiles_1d.psi to normalise its flux map"
            )
        psi_axis, psi_boundary = float(psi_1d[0]), float(psi_1d[-1])
    span = float(psi_boundary) - float(psi_axis)
    if span == 0.0:
        raise ValueError("equilibrium psi_axis and psi_boundary are equal")
    # The DD stores psi as (dim1, dim2) = (R, Z) and the model is (Z, R).  The
    # stored order is tested first so that a square grid -- every VEST grid --
    # is transposed too; "shape != (nz, nr)" never fires on one.
    psi_rz = psi_2d
    if psi_rz.shape == (grid_r.size, grid_z.size):
        psi_rz = psi_rz.T
    elif psi_rz.shape != (grid_z.size, grid_r.size):
        raise ValueError(
            f"equilibrium.time_slice.{time_slice}.profiles_2d.0.psi has shape "
            f"{psi_rz.shape}, which is neither (dim1, dim2) = "
            f"{(grid_r.size, grid_z.size)} nor its transpose"
        )
    # The profile lives on rho_tor_norm; each cell knows only its psi_N.  The
    # slice's own rho_tor_norm(psi_N) carries one to the other -- sqrt(psi_N)
    # is rho_pol, up to 0.15 away.
    # The mapping itself is the process layer's; it masks by the flux threshold
    # alone.
    from vaft.process.profile import map_rho_tor_profile_to_rz

    values = map_rho_tor_profile_to_rz(
        psi_rz, float(psi_axis), float(psi_boundary), rho, profile,
        flux_table=_rho_tor_of_psi_norm(ods, int(time_slice)),
    )
    # The boundary outline decides what is plasma: psi_N <= 1 also holds
    # where psi falls below psi_axis near the coils, which would paint the
    # core density on 1,245 exterior cells up to |Z| = 1.4 m of shot 48224.
    # plasma_cell_weights works on the DD's (R, Z) order; the model is (Z, R).
    outline_r = _array(ods, f"equilibrium.time_slice.{time_slice}.boundary.outline.r")
    outline_z = _array(ods, f"equilibrium.time_slice.{time_slice}.boundary.outline.z")
    if (
        outline_r is not None and outline_z is not None and outline_r.size == outline_z.size
        and int((np.isfinite(outline_r) & np.isfinite(outline_z)).sum()) >= 3
    ):
        from vaft.process.equilibrium import plasma_cell_weights

        psi_norm = (psi_rz - float(psi_axis)) / span
        plasma = plasma_cell_weights(grid_r, grid_z, psi_norm.T, outline_r, outline_z).T >= 0.5
        values = np.where(plasma, values, np.nan)
    labels = {
        "temperature": "Electron Temperature [eV]",
        "density": "Electron Density [m^-3]",
    }
    return Field2D(
        r=grid_r,
        z=grid_z,
        values=values,
        value_label=labels[quantity],
        overlays=tuple(_wall_layers(ods)),
        title=labels[quantity],
    )


def _coil_filament_paths(ods: Any) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """``(label, r, phi, z)`` per non-axisymmetric coil, loop closed."""
    paths = []
    for index in range(_count(ods, "coils_non_axisymmetric.coil")):
        base = f"coils_non_axisymmetric.coil.{index}.conductor.0.elements"
        radius = _get(ods, f"{base}.start_points.r")
        phi = _get(ods, f"{base}.start_points.phi")
        height = _get(ods, f"{base}.start_points.z")
        if radius is None or phi is None or height is None:
            continue
        radius = np.append(radius, _get(ods, f"{base}.end_points.r")[-1])
        phi = np.append(phi, _get(ods, f"{base}.end_points.phi")[-1])
        height = np.append(height, _get(ods, f"{base}.end_points.z")[-1])
        label = _get(ods, f"coils_non_axisymmetric.coil.{index}.name") or f"coil {index}"
        paths.append((str(label), radius, phi, height))
    if not paths:
        raise ValueError(
            "coils_non_axisymmetric carries no conductor element geometry; "
            "run vaft.machine_mapping.coils_non_axisymmetric first"
        )
    return paths


def _coil_set_color(set_label: str, seen_sets: dict[str, str]) -> str:
    """One stable matplotlib cycle color per coil *set*, not per sector."""
    if set_label not in seen_sets:
        seen_sets[set_label] = f"C{len(seen_sets)}"
    return seen_sets[set_label]


def _coil_group(set_label: str, label: str) -> str:
    """``coils_non_axisymmetric/<set>/<coil>``; ``/`` inside a name is not a level."""
    parts = [part.replace("/", "-") for part in (set_label, label)]
    if parts[0] == parts[1]:
        parts = parts[:1]
    return "/".join(["coils_non_axisymmetric", *parts])


def _build_coils_non_axisymmetric_3d(ods: Any, **_: Any) -> Geometry3DLayers:
    """Every non-axisymmetric coil filament as a 3D polyline."""
    layers = []
    seen_sets: dict[str, str] = {}
    for label, radius, phi, height in _coil_filament_paths(ods):
        # One legend entry (and one color) per coil set, not per sector; the
        # sector keeps its identity in ``group``.
        set_label = label.rsplit(" sector", 1)[0]
        first_of_set = set_label not in seen_sets
        x, y, z = cylindrical_to_cartesian(radius, phi, height)
        layers.append(
            Geometry3DLayer(
                x=x,
                y=y,
                z=z,
                label=set_label if first_of_set else "",
                style={"color": _coil_set_color(set_label, seen_sets)},
                group=_coil_group(set_label, label),
            )
        )
    return Geometry3DLayers(
        layers=tuple(layers), title="Non-axisymmetric 3D Coils"
    )


def _build_coils_non_axisymmetric_topview(ods: Any, **_: Any) -> GeometryLayers:
    """Every non-axisymmetric coil filament projected into the top view."""
    layers = []
    seen_sets: dict[str, str] = {}
    for label, radius, phi, _height in _coil_filament_paths(ods):
        set_label = label.rsplit(" sector", 1)[0]
        first_of_set = set_label not in seen_sets
        layers.append(
            GeometryLayer(
                r=radius * np.cos(phi),
                z=radius * np.sin(phi),
                label=set_label if first_of_set else "",
                style={"color": _coil_set_color(set_label, seen_sets)},
            )
        )
    return GeometryLayers(
        layers=tuple(layers),
        x_label="x [m]",
        y_label="y [m]",
        title="Non-axisymmetric 3D Coils (top view)",
    )


#: Toroidal angles [rad] at which an axisymmetric outline (wall, plasma
#: boundary) is drawn in the 3-D machine scene: a wireframe, not a surface.
_MACHINE_3D_CUTS = tuple(np.deg2rad([0.0, 90.0, 180.0, 270.0]))
_MACHINE_3D_RING = np.linspace(0.0, 2.0 * np.pi, 181)


def _toroidal_ring_3d(radius: float, height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return cylindrical_to_cartesian(radius, _MACHINE_3D_RING, height)


def _outline_cuts_3d(
    r: np.ndarray, z: np.ndarray, *, label: str, group: str, style: Mapping[str, Any]
) -> list[Geometry3DLayer]:
    """A closed poloidal outline at every :data:`_MACHINE_3D_CUTS` angle."""
    r = np.append(r, r[0])
    z = np.append(z, z[0])
    layers = []
    for position, phi in enumerate(_MACHINE_3D_CUTS):
        x, y, height = cylindrical_to_cartesian(r, phi, z)
        layers.append(Geometry3DLayer(
            x=x, y=y, z=height, label=label if position == 0 else "", style=style,
            group=f"{group}/phi={np.rad2deg(phi):.0f}deg",
        ))
    return layers


def _cylindrical_position(ods: Any, base: str) -> tuple[float, float, float] | None:
    """``(r, phi, z)`` stored under ``base``; ``None`` when any of the three is missing.

    The 3-D scene places a channel only where the data state all three
    coordinates -- a missing height is not assumed to be the midplane.
    """
    planar = _toroidal_position(ods, base)
    if planar is None:
        return None
    prefix = f"{base}.0" if base.startswith(_LISTED_POSITIONS) and base.endswith(".position") else base
    height = _get(ods, f"{prefix}.z")
    try:
        height = float(np.asarray(height, dtype=float).ravel()[0])
    except (IndexError, TypeError, ValueError):
        return None
    if not np.isfinite(height):
        return None
    return planar[0], planar[1], height


def _diagnostic_layers_3d(ods: Any) -> list[Geometry3DLayer]:
    """:data:`_TOPVIEW_DIAGNOSTICS` in machine Cartesian coordinates, one group per family."""
    layers: list[Geometry3DLayer] = []
    for container, label, kind, style in _TOPVIEW_DIAGNOSTICS:
        count = _count(ods, container)
        if not count:
            continue
        group = f"diagnostics/{container}"
        first_label = True
        if kind in ("segments", "rings"):
            for index in range(count):
                if kind == "segments":
                    base = f"{container}.{index}.line_of_sight"
                    ends = [_cylindrical_position(ods, f"{base}.{point}")
                            for point in ("first_point", "second_point")]
                    if None in ends:
                        continue
                    r, phi, z = (np.array(values) for values in zip(*ends))
                    x, y, height = cylindrical_to_cartesian(r, phi, z)
                else:
                    position = _ring_position(ods, f"{container}.{index}.position")
                    if position is None or position[1] is None:
                        continue  # a missing height is not assumed to be the midplane
                    x, y, height = _toroidal_ring_3d(position[0], position[1])
                layers.append(Geometry3DLayer(
                    x=x, y=y, z=height, label=label if first_label else "", style=style,
                    group=f"{group}/{index}",
                ))
                first_label = False
            continue
        positions = [_cylindrical_position(ods, f"{container}.{index}.position") for index in range(count)]
        positions = [position for position in positions if position is not None]
        if positions:
            r, phi, z = (np.array(values) for values in zip(*positions))
            x, y, height = cylindrical_to_cartesian(r, phi, z)
            layers.append(Geometry3DLayer(
                x=x, y=y, z=height, kind="points", label=label, style=style, group=group,
            ))
    from vaft.plot.machine_geometry import machine_geometry_registry, project_machine_geometry

    shared = machine_geometry_registry(ods, families=(
        "thomson_scattering", "charge_exchange", "langmuir_probes",
        "interferometer", "soft_x_rays",
    ))
    seen: set[str] = set()
    for index, record in enumerate(shared):
        layer = project_machine_geometry(record, "3d")
        if layer is None:
            continue
        name = record.family
        layers.append(replace(layer, label=f"{name} [{record.semantic}]" if name not in seen else "",
                              group=f"diagnostics/{name}/{index}"))
        seen.add(name)
    return layers


def _build_machine_3d(ods: Any, *, time_slice: int = 0, **options: Any) -> Geometry3DLayers:
    """Compose the machine in 3-D: wall and plasma cuts, coils, diagnostics.

    Axisymmetric parts are a wireframe -- the poloidal outline at four
    toroidal angles plus toroidal rings -- because :class:`Geometry3DLayers`
    carries points and polylines, not surfaces.  Diagnostics appear only
    where the ODS stores ``r``, ``phi`` and ``z``.
    """
    layers: list[Geometry3DLayer] = []
    wall_style = {"color": "feature:wall", "lw": 1.0}
    for index, outline in enumerate(_wall_layers(ods)):
        r, z = np.asarray(outline.r, dtype=float), np.asarray(outline.z, dtype=float)
        group = f"machine/wall/limiter {index}"
        layers.extend(_outline_cuts_3d(r, z, label="Limiter" if index == 0 else "",
                                       group=group, style=wall_style))
        for where, position in (("outboard", int(np.argmax(r))), ("inboard", int(np.argmin(r)))):
            x, y, height = _toroidal_ring_3d(r[position], z[position])
            layers.append(Geometry3DLayer(x=x, y=y, z=height, style=wall_style,
                                          group=f"{group}/{where} ring"))
    labelled_pf = False
    for index in range(_count(ods, "pf_active.coil")):
        outlines = _element_outlines(ods, f"pf_active.coil.{index}")
        if not outlines:
            continue
        name = _channel_label(ods, "pf_active.coil.{i}.name", index, f"PF{index + 1}")
        # One ring per spatially separate group: an up/down pair is two rings.
        for part, (r_group, z_group) in enumerate(_element_groups(outlines)):
            x, y, height = _toroidal_ring_3d(float(r_group.mean()), float(z_group.mean()))
            layers.append(Geometry3DLayer(
                x=x, y=y, z=height, label="" if labelled_pf else "PF coils",
                style={"color": "feature:coil", "lw": 1.2},
                group=f"machine/pf_active/{str(name).replace('/', '-')}/{part}",
            ))
            labelled_pf = True
    configured = any(options.get(key) is not None for key in
                     ("geometry_data", "geometry_manifest", "geometry_families"))
    if not configured and _count(ods, "coils_non_axisymmetric.coil"):
        # The composed scene is drawable without the coils, but a coil set
        # the dedicated coil_3d_geometry3d view refuses must not vanish from
        # it silently: the exported scene would simply lack them.
        try:
            coils = _build_coils_non_axisymmetric_3d(ods)
        except ValueError as exc:
            warnings.warn(
                f"machine_geometry3d: coils_non_axisymmetric skipped ({exc})",
                UserWarning, stacklevel=2,
            )
        else:
            layers.extend(replace(layer, group=f"machine/{layer.group}") for layer in coils.layers)
    boundary_r = None if _exclude_crossshot_equilibrium(ods, options) else _array(
        ods, f"equilibrium.time_slice.{time_slice}.boundary.outline.r")
    boundary_z = None if _exclude_crossshot_equilibrium(ods, options) else _array(
        ods, f"equilibrium.time_slice.{time_slice}.boundary.outline.z")
    if boundary_r is not None and boundary_z is not None and boundary_r.size == boundary_z.size > 2:
        layers.extend(_outline_cuts_3d(
            boundary_r, boundary_z, label="Plasma boundary", group="equilibrium/boundary",
            style={"color": "feature:boundary", "lw": 1.0, "linestyle": "--"},
        ))
    if not configured:
        layers.extend(_diagnostic_layers_3d(ods))
    families = ("ec_launchers", "nbi") if not configured else (
        "thomson_scattering", "charge_exchange", "langmuir_probes",
        "interferometer", "soft_x_rays", "coils_non_axisymmetric", "ec_launchers", "nbi",
    )
    shared = _shared_machine_view(ods, "3d", options, families)
    layers.extend(shared.layers)
    if not layers:
        raise ValueError(
            "none of the machine geometry IDS (wall, pf_active, coils_non_axisymmetric, "
            "equilibrium boundary, diagnostics with r/phi/z) are present"
        )
    return Geometry3DLayers(layers=tuple(layers), title=_machine_view_title("Machine Geometry (3D)", shared))


def _machine_3d_reads() -> tuple[str, ...]:
    """What :func:`_build_machine_3d` reads: the top-view positions plus their heights."""
    reads = list(_topview_reads())
    reads += [read[: -len(".r")] + ".z" for read in reads if read.endswith(".r")]
    return (
        *_WALL_LIMITER_READS, *_PF_COIL_READS, *_COIL_3D_READS,
        "equilibrium.time_slice.{i}.boundary.outline.r",
        "equilibrium.time_slice.{i}.boundary.outline.z",
        *reads,
    )


# ---------------------------------------------------------------------------
# Toroidal content of a non-axisymmetric coil excitation (migration slice V5)
# ---------------------------------------------------------------------------

def _coil_set_groups(ods: Any) -> dict[str, str]:
    """Coil identifier -> the set it belongs to, from the mapper's provenance.

    ``coils_non_axisymmetric.code.parameters`` carries one ``<coil_set>`` per
    set with its ``identifier``, and each coil's own ``identifier`` is that
    prefix plus its sector number.  That is the grouping the mapper actually
    made; the coil ``name`` ("MID sector 3") is a display string, and keying
    on it turns any other naming into one one-sector set per coil without
    saying so.  Read the two shapes ``code.parameters`` arrives in, as
    :func:`_mhd_linear_solver_names` does.
    """
    parameters = _get(ods, "coils_non_axisymmetric.code.parameters", "") or ""
    prefixes: dict[str, str] = {}
    if isinstance(parameters, str):
        for attributes in re.findall(r"<coil_set\b([^>]*)>", parameters):
            named = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
            if "identifier" in named:
                prefixes[named["identifier"]] = named.get("name") or named["identifier"]
    else:
        def _children(node: Any, tag: str) -> list[Any]:
            if not isinstance(node, Mapping) or tag not in node:
                return []
            value = node[tag]
            return list(value) if isinstance(value, (list, tuple)) else [value]

        for block in _children(parameters, "coil_set"):
            if "@identifier" in block:
                key = str(_scalar(block["@identifier"]))
                prefixes[key] = str(_scalar(block.get("@name", key)))

    groups: dict[str, str] = {}
    for index in range(_count(ods, "coils_non_axisymmetric.coil")):
        identifier = _get(ods, f"coils_non_axisymmetric.coil.{index}.identifier")
        if identifier is None:
            continue
        identifier = str(identifier)
        match = max(
            (prefix for prefix in prefixes if identifier.startswith(prefix)),
            key=len, default=None,
        )
        if match is not None:
            groups[identifier] = prefixes[match]
    return groups


def _coil_set_excitation(ods: Any, **options: Any) -> list[dict[str, Any]]:
    """Each coil set's sector currents and the toroidal angles they sit at.

    A sector's angle is the mean of its filament's ``phi``, unwrapped along
    the winding before averaging and folded back into one turn afterwards --
    a coil that crosses the branch cut has samples at both ends of the range,
    and their arithmetic mean is on the far side of the machine.

    Sets come from the mapper's own ``<coil_set>`` provenance, matched to each
    coil by identifier prefix.  A document that carries none is refused rather
    than silently drawn as one set per coil, which is what splitting the
    display name on ``" sector"`` does to any other naming.

    One instant is drawn for every set, not one per set: a figure whose
    curves come from different times is not a toroidal pattern.  ``time``
    names it; without one it is the instant of largest total ``|current|``
    across all the sets, because a run's excitation is usually a flat-top and
    the interesting sample is the one that is on.
    """
    count = _count(ods, "coils_non_axisymmetric.coil")
    if count == 0:
        raise ValueError(
            "coils_non_axisymmetric carries no coils; run "
            "vaft.machine_mapping.coils_non_axisymmetric first"
        )
    groups = _coil_set_groups(ods)
    sets: dict[str, dict[str, Any]] = {}
    ungrouped: list[str] = []
    for index in range(count):
        base = f"coils_non_axisymmetric.coil.{index}"
        current = _array(ods, f"{base}.current.data")
        if current is None:
            continue
        phi = _get(ods, f"{base}.conductor.0.elements.start_points.phi")
        if phi is None:
            raise ValueError(
                f"coil {index} carries a current but no filament geometry, so the "
                "toroidal angle its current acts at is unknown"
            )
        phi = np.asarray(phi, dtype=float)
        angle = float(np.mod(np.arctan2(
            np.sin(np.mean(np.unwrap(phi))), np.cos(np.mean(np.unwrap(phi)))
        ), 2.0 * np.pi))
        identifier = _get(ods, f"{base}.identifier")
        set_label = groups.get(str(identifier)) if identifier is not None else None
        if set_label is None:
            ungrouped.append(str(_get(ods, f"{base}.name") or identifier or index))
            continue
        entry = sets.setdefault(
            set_label,
            {"label": set_label, "phi": [], "current": [],
             "time": _array(ods, f"{base}.current.time")},
        )
        entry["phi"].append(angle)
        entry["current"].append(np.atleast_1d(np.asarray(current, dtype=float)))

    if ungrouped:
        raise ValueError(
            f"{len(ungrouped)} excited coil(s) ({', '.join(ungrouped[:4])}"
            f"{' ...' if len(ungrouped) > 4 else ''}) match no <coil_set> block in "
            "coils_non_axisymmetric.code.parameters, so which toroidal array they "
            "belong to is unknown; a mode number read off an arbitrary grouping "
            "means nothing. Map the geometry with "
            "vaft.machine_mapping.coils_non_axisymmetric, which records the sets."
        )
    if not sets:
        raise ValueError(
            "coils_non_axisymmetric carries geometry but no coil currents; "
            "overlay a run's excitation with "
            "vaft.machine_mapping.coils_non_axisymmetric.apply_coil_excitation"
        )

    stacked: dict[str, np.ndarray] = {}
    for label, entry in sets.items():
        lengths = {values.size for values in entry["current"]}
        if len(lengths) != 1:
            raise ValueError(
                f"coil set {label!r} holds current records of {sorted(lengths)} "
                "samples; the sectors of one set must share a time base for a "
                "toroidal pattern to be read off them at an instant"
            )
        stacked[label] = np.vstack(entry["current"])
        times = entry["time"]
        if times is not None and np.asarray(times).size != stacked[label].shape[1]:
            raise ValueError(
                f"coil set {label!r} records {stacked[label].shape[1]} current "
                f"samples against {np.asarray(times).size} times"
            )

    spans = {values.shape[1] for values in stacked.values()}
    if len(spans) != 1:
        raise ValueError(
            "the coil sets hold current records of "
            f"{sorted(spans)} samples; one figure draws one instant, and these "
            "sets cannot be read at the same one"
        )
    bases = [entry["time"] for entry in sets.values() if entry["time"] is not None]
    times = None if not bases else np.asarray(bases[0], dtype=float)
    if times is not None:
        for other in bases[1:]:
            if not np.allclose(np.asarray(other, dtype=float), times):
                raise ValueError(
                    "the coil sets carry different time bases, so one instant "
                    "cannot be drawn for all of them"
                )

    requested = options.get("time")
    if requested is None:
        # One instant for the whole figure, chosen from every set together.
        total = sum(np.sum(np.abs(values), axis=0) for values in stacked.values())
        index = int(np.argmax(total))
    elif times is None:
        raise ValueError(
            f"the coil currents carry no current.time, so time={float(requested):g} s "
            "cannot be located"
        )
    else:
        target = float(requested)
        low, high = float(np.min(times)), float(np.max(times))
        if not low <= target <= high:
            # Snapping would draw an end of the record under the caller's own
            # label, which is the failure the spectrum renderer's psi_n guard
            # exists to prevent.
            raise ValueError(
                f"time={target:g} s is outside the recorded current "
                f"[{low:g}, {high:g}] s"
            )
        index = int(np.argmin(np.abs(times - target)))

    rows: list[dict[str, Any]] = []
    for label, entry in sets.items():
        order = np.argsort(entry["phi"])
        rows.append({
            "label": label,
            "phi": np.asarray(entry["phi"], dtype=float)[order],
            "current": stacked[label][order, index],
            "time": None if times is None else float(times[index]),
        })
    return rows


def _coil_excitation_title(rows: Sequence[Mapping[str, Any]], heading: str) -> str:
    """The heading with the instant every set was read at.

    ``_coil_set_excitation`` draws one instant for the whole figure, so there
    is one to name; a record with no ``current.time`` has none, and the title
    then says nothing rather than inventing a number.
    """
    instants = {row["time"] for row in rows}
    if len(instants) != 1:  # pragma: no cover - the excitation enforces one
        raise ValueError(f"one figure draws one instant; got {sorted(instants)}")
    instant = next(iter(instants))
    return heading if instant is None else f"{heading} at t={instant:.4g} s"


#: Sector currents and harmonic amplitudes are discrete samples: a marker
#: each, and no line asserting a value between two coils or two mode numbers.
_DISCRETE_SAMPLES = {"marker": "o", "linestyle": "none"}


def _build_coil_3d_profile_current(ods: Any, **options: Any) -> Profile1D:
    """The sector currents of each coil set against toroidal angle.

    One marker per sector: this *is* the waveform a discrete coil set makes,
    and drawing a continuous line through it would assert a shape between the
    coils that the currents do not carry.
    """
    rows = _coil_set_excitation(ods, **options)
    values = np.concatenate([row["current"] for row in rows])
    display = resolve_display(
        "A", unit=options.get("unit", "auto"), subject="coil_3d", data=values,
    )
    series = tuple(
        Series(
            x=np.degrees(row["phi"]),
            y=row["current"] * display.scale,
            label=f"{row['label']} ({row['phi'].size} sectors)",
            style=_DISCRETE_SAMPLES,
        )
        for row in rows
    )
    return Profile1D(
        series=series,
        coordinate_label=r"toroidal angle $\phi$ [deg]",
        y_label="coil current per filament",
        y_unit=display.unit,
        x_limits=(0.0, 360.0),
        title=_coil_excitation_title(rows, "Non-axisymmetric coil excitation"),
        display=display,
    )


def _build_coil_3d_spectrum_current(ods: Any, **options: Any) -> Profile1D:
    r"""The toroidal mode content of each coil set's excitation.

    ``|C_n|`` from :func:`vaft.process.coils_non_axisymmetric.toroidal_mode_decomposition`,
    whose ``exp(-i n phi)`` kernel is GPEC's own.  ``modes`` selects the
    harmonics; the default runs to the last one the sectors resolve,
    ``floor((K-1)/2)``, because beyond that a coil set aliases and a bar drawn
    there reports a neighbour's amplitude as its own.
    """
    from vaft.process.coils_non_axisymmetric import toroidal_mode_decomposition

    rows = _coil_set_excitation(ods, **options)
    requested = options.get("modes")
    values = np.concatenate([row["current"] for row in rows])
    display = resolve_display(
        "A", unit=options.get("unit", "auto"), subject="coil_3d", data=values,
    )
    series = []
    aliased = []
    for row in rows:
        sectors = row["phi"].size
        limit = (sectors - 1) // 2
        modes = (
            [int(n) for n in requested] if requested is not None
            else list(range(0, limit + 1))
        )
        coefficients = toroidal_mode_decomposition(row["phi"], row["current"], modes)
        amplitude = np.asarray([abs(coefficients[n]) for n in modes], dtype=float)
        series.append(
            Series(
                x=np.asarray(modes, dtype=float),
                y=amplitude * display.scale,
                label=f"{row['label']} ({sectors} sectors, |n| <= {limit} resolved)",
                style=_DISCRETE_SAMPLES,
            )
        )
        if any(abs(n) > limit for n in modes):
            aliased.append(row["label"])
    title = _coil_excitation_title(rows, "Coil-current toroidal spectrum")
    if aliased:
        title += f" — aliased above the resolved band: {', '.join(aliased)}"
    return Profile1D(
        series=tuple(series),
        coordinate_label=r"toroidal mode number $n$",
        # Per filament, as `coil.current.data` stores it: the winding is
        # `coil.turns` and the mapper keeps the two apart, so a reader who
        # wants ampere-turns multiplies. Said on the axis because the
        # difference is a factor of 20 on VEST.
        y_label=r"$|C_n|$ per filament",
        y_unit=display.unit,
        title=title,
        display=display,
    )


_COIL_3D_EXCITATION_READS = (
    # The sets the mapper grouped the coils into, and the identifier each
    # coil is matched to a set by.
    "coils_non_axisymmetric.code.parameters",
    "coils_non_axisymmetric.coil.{i}.identifier",
    "coils_non_axisymmetric.coil.{i}.name",
    "coils_non_axisymmetric.coil.{i}.current.data",
    "coils_non_axisymmetric.coil.{i}.current.time",
    "coils_non_axisymmetric.coil.{i}.conductor.0.elements.start_points.phi",
)

RECIPES["coil_3d_profile_current"] = CallableRecipe(
    builder=_build_coil_3d_profile_current,
    description="Sector currents of each non-axisymmetric coil set against toroidal angle.",
    reads=_COIL_3D_EXCITATION_READS,
    backend=NEUTRAL,
)

RECIPES["coil_3d_spectrum_current"] = CallableRecipe(
    builder=_build_coil_3d_spectrum_current,
    description="Toroidal mode content |C_n| of each non-axisymmetric coil set's excitation.",
    reads=_COIL_3D_EXCITATION_READS,
    backend=NEUTRAL,
)


RECIPES["soft_x_rays_geometry_lines_of_sight"] = CallableRecipe(
    builder=_build_lines_of_sight,
    description="One polyline per detector line of sight, over the wall outline.",
    reads=("soft_x_rays.channel.{i}.line_of_sight.first_point.r", "soft_x_rays.channel.{i}.line_of_sight.first_point.z", "soft_x_rays.channel.{i}.line_of_sight.second_point.r", "soft_x_rays.channel.{i}.line_of_sight.second_point.z", "soft_x_rays.channel.{i}.name", *_WALL_LIMITER_READS),
    backend=NEUTRAL,
)
RECIPES["coil_3d_geometry3d"] = CallableRecipe(
    builder=_build_coils_non_axisymmetric_3d,
    description="Every non-axisymmetric coil filament as a 3D machine-coordinate polyline.",
    reads=_COIL_3D_READS,
    backend=NEUTRAL,
)
RECIPES["machine_geometry3d"] = CallableRecipe(
    builder=_build_machine_3d,
    description="Wall and plasma-boundary cuts, PF rings, 3D coils and diagnostics in machine Cartesian coordinates.",
    reads=_machine_3d_reads(),
    backend=NEUTRAL,
)
RECIPES["coil_3d_geometry_topview"] = CallableRecipe(
    builder=_build_coils_non_axisymmetric_topview,
    description="Non-axisymmetric coil filaments projected into the machine top view.",
    reads=_COIL_3D_READS,
    backend=NEUTRAL,
)
RECIPES["pf_coil_geometry_poloidal"] = CallableRecipe(
    builder=_build_pf_coil_geometry,
    description="Every PF coil's elements (rectangle or outline), one colour per coil.",
    reads=_PF_COIL_READS,
    backend=NEUTRAL,
)
RECIPES["passive_structure_geometry_poloidal"] = CallableRecipe(
    builder=_build_passive_structure_geometry,
    description="The passive conducting structure drawn as one structure.",
    reads=_PF_PASSIVE_READS,
    backend=NEUTRAL,
)
RECIPES["passive_structure_geometry_wall_mode"] = CallableRecipe(
    builder=_build_wall_mode_shape,
    description="One segment-local wall eigenmode coloured onto the passive structure.",
    reads=_WALL_MODE_READS,
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_wall_mode_basis_ods subscripts the ODS and may write em_coupling.code.parameters',
)
RECIPES["pf_plasma_geometry_poloidal"] = CallableRecipe(
    builder=_build_pf_plasma_geometry,
    description="The plasma-current elements of pf_plasma, coloured by current.",
    reads=("pf_plasma.time", "pf_plasma.element.{i}.current", "pf_plasma.element.{i}.area", "pf_plasma.element.{i}.geometry.geometry_type", *_element_reads("pf_plasma"), *_WALL_LIMITER_READS),
    backend=NEUTRAL,
)


def _stored_bootstrap_series(ods: Any, time_slice: Any = None) -> dict[str, Any] | None:
    """Whatever bootstrap current the ODS already carries, as a one-series model set."""
    index = 0 if time_slice is None else int(time_slice)
    base = f"core_profiles.profiles_1d.{index}"
    values = _array(ods, f"{base}.j_bootstrap")
    grid = _array(ods, f"{base}.grid.rho_tor_norm")
    if values is None or grid is None or values.size != grid.size:
        return None
    label = "stored"
    try:
        if "core_profiles.code.name" in ods:
            written_by = str(ods["core_profiles.code.name"]).strip()
            if written_by:
                label = written_by.lower()
    except (KeyError, ValueError, TypeError):
        pass
    return {
        "rho_tor_norm": grid,
        "series": {label: {"j_bootstrap": values, "source": "stored"}},
        "provenance": {},
    }


def _neoclassical_bootstrap_available(ods: Any) -> str | None:
    """Why this input cannot support the bootstrap comparison, or ``None``.

    The pressure gradients need an electron density, which ``core_profiles`` spells
    either ``density_thermal`` or ``density`` -- a requirement no single declared path
    expresses, and the reason this predicate exists rather than another entry in
    ``required_paths``. Without it a temperature-only fit is advertised as supporting
    the plot and then raises from the provider.
    """
    for index in range(max(_count(ods, "core_profiles.profiles_1d"), 1)):
        base = f"core_profiles.profiles_1d.{index}.electrons"
        if any(_array(ods, f"{base}.{leaf}") is not None for leaf in ("density_thermal", "density")):
            return None
    return "core_profiles.profiles_1d.{i}.electrons.density_thermal (or density)"


def _build_neoclassical_bootstrap(ods: Any, **options: Any) -> Profile1D:
    """Bootstrap-current profiles from each neoclassical model, on one radial axis.

    One series per model. The analytic ones are evaluated here through
    :func:`vaft.validation.neoclassical.bootstrap_models`, which composes the ODS-level
    provider; a solver result already written to ``core_profiles.j_bootstrap`` joins them
    under the name of whatever wrote it, so a NEO run mapped by
    :mod:`vaft.machine_mapping.neoclassical` appears beside the formulas it is there to
    be compared with.

    A caller who has already run the study passes ``rows=`` and nothing is recomputed,
    the arrangement ``_build_wall_reduction_convergence`` uses -- and it is spelled
    ``rows`` there and here for the same reason: ``models=`` already means something in
    :func:`~vaft.validation.neoclassical.bootstrap_models`, namely which analytic
    formulations to evaluate, and it keeps that meaning as a plot option.

    NEO solves a handful of surfaces, so its profile is NaN outside them. That is carried
    as a ``valid_mask`` rather than silently interpolated: the gap in the line is the
    honest statement that the solver was not asked about those radii.
    """
    models = options.get("rows")
    if models is None:
        from vaft.validation.neoclassical import bootstrap_models

        keys = (
            "models", "z_eff", "impurity", "rho_range", "ion_index", "time_slice",
            "include_stored",
        )
        passed = {key: options[key] for key in keys if key in options}
        if passed.get("models") is not None:
            # A misspelt model is the caller's mistake, not missing data: it is
            # refused here so the fallback below cannot hide it.
            from vaft.omas.neoclassical import MODELS as known_models

            asked = (passed["models"],) if isinstance(passed["models"], str) else tuple(passed["models"])
            unknown = [name for name in asked if name not in known_models]
            if unknown:
                raise ValueError(f"model must be one of {known_models}; got {unknown!r}")
        try:
            models = bootstrap_models(ods, **passed)
        except ValueError as error:
            # The analytic models need an effective charge, and the provider
            # refuses to invent one. A solver result already in the ODS is still
            # worth drawing on its own, so fall back to it rather than showing
            # nothing -- but only when the caller did not ask for it to be left
            # out, and only when there is one; otherwise say why nothing is drawn.
            stored = (
                _stored_bootstrap_series(ods, passed.get("time_slice"))
                if passed.get("include_stored", True)
                else None
            )
            if stored is None:
                raise
            # The provider's reason is the only account of why the analytic
            # curves are missing (no z_eff, no ion temperature, ...); swallowed,
            # the figure silently showed the stored curve alone (cold review
            # plot F3).
            warnings.warn(
                f"analytic bootstrap models not drawn, only the stored profile: {error}",
                UserWarning,
                stacklevel=2,
            )
            models = stored

    grid = np.asarray(models["rho_tor_norm"], dtype=float)
    order = tuple(options.get("order", ("neo", "sauter", "redl")))
    names = [name for name in order if name in models["series"]]
    names += [name for name in sorted(models["series"]) if name not in names]

    series: list[Series] = []
    for name in names:
        values = np.asarray(models["series"][name]["j_bootstrap"], dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            continue
        series.append(
            Series(
                x=grid,
                y=values,
                label=name,
                valid_mask=finite if not finite.all() else None,
                style={"lw": 1.4} if name in ("sauter", "redl") else {"lw": 1.8},
            )
        )
    if not series:
        raise ValueError("no model produced a finite bootstrap-current profile")

    time = models.get("provenance", {}).get("time")
    return Profile1D(
        series=tuple(series),
        coordinate_label="rho_tor_norm",
        y_label="Bootstrap current density",
        y_unit="A.m^-2",
        title=(
            "Neoclassical bootstrap current"
            + ("" if time is None else f" at {float(time):.4g} s")
        ),
    )


RECIPES["passive_structure_overview_wall_time"] = CallableRecipe(
    builder=_build_wall_mode_spectrum,
    description="Decay-time spectrum of the wall's segment-wise eigenmodes.",
    reads=_WALL_MODE_READS,
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_wall_mode_basis_ods and compute_impedance_matrices_ods subscript the ODS',
)
RECIPES["passive_structure_overview_wall_reduction"] = CallableRecipe(
    builder=_build_wall_reduction_convergence,
    description="Reduced-wall response error against retained order, per selection rule.",
    reads=(*_WALL_MODE_READS, *_MAGNETICS_SENSOR_READS, "pf_active.time"),
    backend=OMAS_BOUND,
    reason='vaft.validation.wall_reduction.wall_system deep-copies the ODS',
)
RECIPES["passive_structure_field_wall_reduction"] = CallableRecipe(
    builder=_build_wall_reduction_map,
    description="The wall's poloidal flux on the equilibrium region: full, reduced or their difference.",
    reads=(*_WALL_MODE_READS, "pf_active.time"),
    backend=OMAS_BOUND,
    reason='vaft.validation.wall_reduction.wall_system deep-copies the ODS and compute_point_response_matrices_ods subscripts it',
)
RECIPES["neoclassical_profile_bootstrap_current"] = CallableRecipe(
    builder=_build_neoclassical_bootstrap,
    description=(
        "Bootstrap current density from each neoclassical model on one radial axis: "
        "the Sauter and Redl formulas, and a solver result the ODS already carries."
    ),
    available=_neoclassical_bootstrap_available,
    reads=("core_profiles.time", "core_profiles.code.name", "core_profiles.profiles_1d.{i}.grid.rho_tor_norm", "core_profiles.profiles_1d.{i}.electrons.density_thermal", "core_profiles.profiles_1d.{i}.electrons.density", "core_profiles.profiles_1d.{i}.electrons.temperature", "core_profiles.profiles_1d.{i}.ion.{j}.density_thermal", "core_profiles.profiles_1d.{i}.ion.{j}.density", "core_profiles.profiles_1d.{i}.ion.{j}.temperature", "core_profiles.profiles_1d.{i}.ion.{j}.z_ion", "core_profiles.profiles_1d.{i}.zeff", "core_profiles.profiles_1d.{i}.j_bootstrap", "core_profiles.profiles_1d.{i}.time", "core_profiles.vacuum_toroidal_field.b0", "equilibrium.time_slice.{i}.profiles_1d.trapped_fraction", "equilibrium.time_slice.{i}.profiles_1d.gm1", "equilibrium.time_slice.{i}.profiles_1d.gm2", *_EQUILIBRIUM_SLICE_READS, *_EFIT_CONSTRAINT_READS),
    backend=OMAS_BOUND,
    reason='vaft.validation.neoclassical.bootstrap_models subscripts the ODS; the stored-series fallback reads core_profiles.code.name with `in`',
)


# --- Gyrokinetics: local flux tube (gyrokinetics_local) and radial
# turbulent transport (core_transport) ----------------------------------------
#
# Standardized views: they read the IMAS IDS in its own (GKDB) normalisation and
# never convert to solver-native units -- that lives in vaft.machine_mapping. A
# `gyrokinetics_local` IDS holds ONE local simulation, so a comparison is several
# entries; what makes two entries comparable is checked from each IDS's own
# metadata and stated on the figure, never assumed from the overlay.

_GK = "gyrokinetics_local"
_GK_FIELDS = ("phi_potential", "a_field_parallel", "b_field_parallel")


def _gk_parameter(obj: Any, key: str, base: str = _GK) -> str | None:
    """One ``<key>value</key>`` entry of ``<base>.code.parameters``, or ``None``."""
    text = _get(obj, f"{base}.code.parameters")
    if not text:
        return None
    match = re.search(fr"<{key}>(.*?)</{key}>", str(text))
    return match.group(1) if match else None


def _gk_label(label: str, obj: Any) -> str:
    code = _get(obj, f"{_GK}.code.name") or "gyrokinetics_local"
    extras = []
    sat = _gk_parameter(obj, "sat_rule")
    if sat is not None:
        extras.append(f"SAT{sat}")
    field = _get(obj, f"{_GK}.model.include_a_field_parallel")
    if field is not None:
        extras.append("EM" if int(field) else "ES")
    text = " ".join([str(code), *extras])
    if not label:
        return text
    # a caller's label is kept and only what it does not already say is added
    # ("CGYRO" -> "CGYRO EM", never "CGYRO: CGYRO EM")
    missing = [token for token in text.split() if token not in label.split()]
    return " ".join([label, *missing])


def _gk_signature(obj: Any) -> dict[str, Any]:
    """What must agree for two local runs to be one comparison."""
    charges = tuple(
        _get(obj, f"{_GK}.species.{s}.charge_norm") for s in range(_count(obj, f"{_GK}.species"))
    )
    return {
        "surface (r_minor_norm)": _get(obj, f"{_GK}.flux_surface.r_minor_norm"),
        "q": _get(obj, f"{_GK}.flux_surface.q"),
        "magnetic shear": _get(obj, f"{_GK}.flux_surface.magnetic_shear_r_minor"),
        "species": charges,
        "species state": tuple(tuple(_get(obj, f"{_GK}.species.{i}.{key}") for key in
            ("mass_norm", "density_norm", "temperature_norm", "density_log_gradient_norm", "temperature_log_gradient_norm"))
            for i in range(_count(obj, f"{_GK}.species"))),
        "beta": _get(obj, f"{_GK}.species_all.beta_reference"),
        "rotation": _get(obj, f"{_GK}.species_all.velocity_tor_norm"),
        "ExB shear": _get(obj, f"{_GK}.species_all.shearing_rate_norm"),
        "field model": (_get(obj, f"{_GK}.model.include_a_field_parallel"),
                        _get(obj, f"{_GK}.model.include_b_field_parallel")),
        "frequency sign convention": _gk_parameter(obj, "frequency_sign_convention"),
        "normalisation": _gk_parameter(obj, "normalisation"),
    }


def _gk_mismatches(entries: Sequence[tuple[str, Any]]) -> list[str]:
    """Keys on which the entries disagree (scalars to 1e-3 relative)."""
    signatures = [_gk_signature(obj) for _label, obj in entries]
    if len(signatures) < 2:
        return []
    out = []
    for key in signatures[0]:
        values = [sig[key] for sig in signatures]
        first = values[0]
        for other in values[1:]:
            if isinstance(first, (int, float)) and isinstance(other, (int, float)):
                if not np.isclose(float(first), float(other), rtol=1e-3, atol=0.0):
                    out.append(key)
                    break
            elif first != other:
                out.append(key)
                break
    return out


def _labelled(entries: Sequence[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Entry labels only when there is more than one entry to tell apart."""
    entries = list(entries)
    return entries if len(entries) > 1 else [("", obj) for _label, obj in entries]


def _gk_assessments(entries, options=None):
    from vaft.process.gyrokinetic_comparison import local_result_signature, assess_comparison
    options = options or {}
    if len(entries)<2: return []
    first = local_result_signature(entries[0][1])
    return [{"entry":label,"intent":result.intent,"axes":dict(result.axes)}
            for label,obj in entries[1:]
            for result in [assess_comparison(first,local_result_signature(obj),
                intent=options.get("comparison_intent","exploratory_overlay"),
                controlled=options.get("controlled_differences",()))]]


def _gk_title(base: str, entries: Sequence[tuple[str, Any]], options=None) -> str:
    mismatches = _gk_mismatches(entries)
    title = base + (f" — unmatched: {', '.join(mismatches)}" if mismatches else "")
    assessments = _gk_assessments(entries,options)
    if assessments:
        flags = sorted({axis+": "+v["status"] for assessment in assessments
                        for axis,v in assessment["axes"].items() if v["status"]!="matched"})
        if flags: title += " ["+"; ".join(flags)+"]"
    return title


#: The plots that read ``include_unconverged=`` (declared-only, see
#: :data:`vaft.plot.backend.options.DECLARED_ONLY_OPTIONS`): the two linear
#: spectra and the overview that composes them.  Any other plot refuses it.
UNCONVERGED_MODE_PLOTS = frozenset({
    "gyrokinetics_spectrum_growth_rate",
    "gyrokinetics_spectrum_frequency",
    "gyrokinetics_overview",
})


def _gk_unconverged(obj: Any, mode: str) -> bool:
    """An initial-value eigenmode that reached no tolerance (``growth_rate_tolerance`` is
    written only for a converged run): its last-step value is not an eigenvalue."""
    return (_get(obj, f"{mode}.initial_value_run") == 1
            and _get(obj, f"{mode}.growth_rate_tolerance") is None)


def _gk_linear_series(label: str, obj: Any, leaf: str, *, include_unconverged: bool = False,
                      short: bool = False) -> list[Series]:
    """One series per eigenmode index over ``linear.wavevector[:]``; absent modes are NaN.

    Unconverged initial-value modes are left out unless ``include_unconverged``."""
    waves = _count(obj, f"{_GK}.linear.wavevector")
    if not waves:
        return []
    ky = np.full(waves, np.nan)
    modes = max(_count(obj, f"{_GK}.linear.wavevector.{k}.eigenmode") for k in range(waves))
    values = np.full((waves, max(modes, 1)), np.nan)
    for k in range(waves):
        wave = f"{_GK}.linear.wavevector.{k}"
        ky[k] = _get(obj, f"{wave}.binormal_wavevector_norm", np.nan)
        for m in range(_count(obj, f"{wave}.eigenmode")):
            if not include_unconverged and _gk_unconverged(obj, f"{wave}.eigenmode.{m}"):
                continue
            value = _get(obj, f"{wave}.eigenmode.{m}.{leaf}")
            if value is not None:
                values[k, m] = float(value)
    order = np.argsort(ky)
    name = _gk_label(label, obj)
    drawn = [m for m in range(values.shape[1]) if not np.all(np.isnan(values[:, m]))]
    series = []
    for m in drawn:
        if short:   # inside an overview whose suptitle names the run
            text = f"mode {m + 1}" if len(drawn) > 1 else ""
        else:
            text = name if m == 0 else f"{name} (mode {m + 1})"
        series.append(Series(
            x=ky[order], y=values[order, m],
            label=text,
            style={} if m == 0 else {"linestyle": ":"},
        ))
    return series


def _gk_spectrum_available(leaf: str):
    def available(obj: Any) -> str | None:
        for k in range(_count(obj, f"{_GK}.linear.wavevector")):
            wave = f"{_GK}.linear.wavevector.{k}"
            for m in range(_count(obj, f"{wave}.eigenmode")):
                mode = f"{wave}.eigenmode.{m}"
                if _has(obj, f"{mode}.{leaf}") and not _gk_unconverged(obj, mode):
                    return None
        return f"no converged {_GK}.linear eigenmode carries {leaf}"
    return available


def _build_gk_growth_rate(entries: Sequence[tuple[str, Any]], **options: Any) -> Profile1D:
    include = bool(options.get("include_unconverged", False))
    series = [s for label, obj in _labelled(entries)
              for s in _gk_linear_series(label, obj, "growth_rate_norm", include_unconverged=include,
                                         short=bool(options.get("_short_labels")))]
    if not series:
        raise ValueError(f"no converged {_GK}.linear growth rates in this input "
                         "(include_unconverged=True draws initial-value runs that reached none)")
    return Profile1D(
        series=tuple(series),
        coordinate_label=r"$k_y\rho_{ref}$",
        y_label=r"$\gamma\,R_0/v_{th,ref}$",
        title=_gk_title("Growth rate", entries, options),
        metadata={"comparison": _gk_assessments(entries, options), "x": "binormal_wavevector_norm", "y": "growth_rate_norm",
                  "normalisation": "GKDB: L_ref=R0, B_ref=Btor(R0), v_thref=sqrt(2Te/mD)"},
    )


def _build_gk_frequency(entries: Sequence[tuple[str, Any]], **options: Any) -> Profile1D:
    include = bool(options.get("include_unconverged", False))
    series = [s for label, obj in _labelled(entries)
              for s in _gk_linear_series(label, obj, "frequency_norm", include_unconverged=include,
                                         short=bool(options.get("_short_labels")))]
    if not series:
        raise ValueError(f"no converged {_GK}.linear frequencies in this input")
    conventions = {_gk_parameter(obj, "frequency_sign_convention") for _label, obj in entries}
    if conventions == {"ion_diamagnetic_negative"}:
        sign = "ion dia. < 0"
    elif None in conventions and len(conventions) == 1:
        sign = "sign convention not recorded"
    else:
        sign = "sign conventions differ"
    return Profile1D(
        series=tuple(series),
        coordinate_label=r"$k_y\rho_{ref}$",
        y_label=fr"$\omega\,R_0/v_{{th,ref}}$ ({sign})",
        title=_gk_title("Frequency", entries, options),
        metadata={"comparison": _gk_assessments(entries, options), "x": "binormal_wavevector_norm", "y": "frequency_norm",
                  "frequency_sign_convention": sorted(c or "unrecorded" for c in conventions)},
    )


def _gk_species_label(obj: Any, index: int) -> str:
    charge = _get(obj, f"{_GK}.species.{index}.charge_norm")
    if charge is None:
        return f"species {index + 1}"
    return "e" if float(charge) < 0 else f"Z={float(charge):g}"


_FLUX_WORD = {"energy": "Energy", "particles": "Particle"}


def _gk_flux_spectrum_available(quantity: str):
    def available(obj: Any) -> str | None:
        if not _has(obj, f"{_GK}.non_linear.binormal_wavevector_norm"):
            return f"no {_GK}.non_linear.binormal_wavevector_norm"
        for field in _GK_FIELDS:
            if _has(obj, f"{_GK}.non_linear.fluxes_2d_k_x_sum.{quantity}_{field}"):
                return None
        return f"no ky-resolved {quantity} flux (non_linear.fluxes_2d_k_x_sum)"
    return available


_GK_FLUX_TAIL = 1e-2


def _gk_flux_builder(quantity: str, y_label: str):
    def builder(entries: Sequence[tuple[str, Any]], **options: Any) -> Profile1D:
        series = []
        for label, obj in _labelled(entries):
            ky = _array(obj, f"{_GK}.non_linear.binormal_wavevector_norm")
            if ky is None:
                continue
            total = None
            for field in _GK_FIELDS:
                values = _array(obj, f"{_GK}.non_linear.fluxes_2d_k_x_sum.{quantity}_{field}")
                if values is not None:
                    total = values if total is None else total + values
            if total is None:
                continue
            total = np.atleast_2d(total)
            name = _gk_label(label, obj)
            order = np.argsort(ky)
            for s in range(total.shape[0]):
                species = _gk_species_label(obj, s)
                series.append(Series(x=ky[order], y=total[s][order],
                                     label=species if options.get("_short_labels") else f"{name} {species}"))
        if not series:
            raise ValueError(f"no ky-resolved {quantity} flux in this input")
        quasi = {_get(obj, f"{_GK}.non_linear.quasi_linear") for _label, obj in entries}
        kind = "quasilinear" if quasi == {1} else ("nonlinear" if quasi == {0} else "mixed QL/NL")
        # Display range only: beyond the last k_y where any species carries at least
        # _GK_FLUX_TAIL of its peak |flux| the curves are flat at zero (TGLF's grid
        # reaches the ETG range); nothing is dropped from the model's series.
        x_end = 0.0
        for item in series:
            y = np.abs(np.asarray(item.y, dtype=float))
            peak = np.nanmax(y) if y.size else 0.0
            if peak > 0:
                x_end = max(x_end, float(np.max(np.asarray(item.x)[y >= _GK_FLUX_TAIL * peak])))
        x_full = max(float(np.nanmax(item.x)) for item in series)
        x_limits = (0.0, min(x_full, 1.1 * x_end)) if 0 < x_end < x_full else None
        return Profile1D(
            series=tuple(series),
            x_limits=x_limits,
            coordinate_label=r"$k_y\rho_{ref}$",
            y_label=y_label + " (bin contribution)",
            title=_gk_title(f"{_FLUX_WORD[quantity]} flux, {kind}", entries, options),
            metadata={"comparison": _gk_assessments(entries, options), "representation": "discrete bin-integrated contribution", "x": "non_linear.binormal_wavevector_norm",
                      "y": f"non_linear.fluxes_2d_k_x_sum.{quantity}_* (summed over fields)"},
        )
    return builder


def _gk_eigenfunction_available(obj: Any) -> str | None:
    for k in range(_count(obj, f"{_GK}.linear.wavevector")):
        if _has(obj, f"{_GK}.linear.wavevector.{k}.eigenmode.0.fields.phi_potential_perturbed_norm"):
            return None
    return f"no {_GK}.linear eigenmode carries a phi eigenfunction"


def _build_gk_eigenfunction(obj: Any, **options: Any) -> Profile1D:
    """phi of the most unstable leading eigenmode against the DD's poloidal angle.

    The complex amplitude is read as written (``_array`` would drop the imaginary
    part); its phase convention is the mapping's, stated in the eigenmode's
    ``code.parameters``, and repeated in the title.
    """
    best, best_gamma = None, -np.inf
    for k in range(_count(obj, f"{_GK}.linear.wavevector")):
        mode = f"{_GK}.linear.wavevector.{k}.eigenmode.0"
        if not _has(obj, f"{mode}.fields.phi_potential_perturbed_norm") or _gk_unconverged(obj, mode):
            continue
        gamma = _get(obj, f"{mode}.growth_rate_norm", -np.inf)
        if gamma is not None and float(gamma) > best_gamma:
            best, best_gamma = k, float(gamma)
    if best is None:
        raise ValueError(f"no converged {_GK}.linear eigenmode carries a phi eigenfunction")
    mode = f"{_GK}.linear.wavevector.{best}.eigenmode.0"
    angle = _array(obj, f"{mode}.angle_pol")
    phi = np.asarray(_get(obj, f"{mode}.fields.phi_potential_perturbed_norm"), dtype=complex)
    phi = phi[:, -1] if phi.ndim == 2 else phi
    ky = _get(obj, f"{_GK}.linear.wavevector.{best}.binormal_wavevector_norm")
    normalisation = _gk_parameter(obj, "field_normalisation", base=mode) or "as stored"
    x = angle / np.pi
    return Profile1D(
        series=(
            Series(x=x, y=np.abs(phi), label=r"$|\phi|$", style={"color": "emphasis:strong"}),
            Series(x=x, y=phi.real, label=r"Re $\phi$"),
            Series(x=x, y=phi.imag, label=r"Im $\phi$"),
        ),
        coordinate_label=r"angle_pol / $\pi$",
        y_label=r"$\phi$",
        title=fr"Eigenfunction, $k_y\rho_{{ref}}$ = {float(ky):.3g}",
        metadata={"angle": "clockwise from the LFS midplane (DD angle_pol)",
                  "field_normalisation": normalisation},
    )


def _gk_local_state_lines(obj: Any) -> list[str]:
    """The local state the run was given, as text (species gradients in R0/L)."""
    fs = f"{_GK}.flux_surface"
    lines = []
    for label, path, fmt in (
        ("r/R0", f"{fs}.r_minor_norm", ".3f"), ("q", f"{fs}.q", ".3f"),
        ("s", f"{fs}.magnetic_shear_r_minor", ".3f"), ("kappa", f"{fs}.elongation", ".3f"),
        ("beta_ref", f"{_GK}.species_all.beta_reference", ".3g"),
    ):
        value = _get(obj, path)
        lines.append(f"{label} = {format(float(value), fmt)}" if value is not None
                     else f"{label}: unavailable")
    gradients = []
    for s in range(_count(obj, f"{_GK}.species")):
        base = f"{_GK}.species.{s}"
        ln = _get(obj, f"{base}.density_log_gradient_norm")
        lt = _get(obj, f"{base}.temperature_log_gradient_norm")
        if ln is not None and lt is not None:
            gradients.append(f"{_gk_species_label(obj, s):>4s} {float(ln):5.2f} {float(lt):5.2f}")
    if gradients:
        lines += ["", "    R0/Ln R0/LT", *gradients]
    code = _get(obj, f"{_GK}.code.name")
    if code:
        commit = _get(obj, f"{_GK}.code.commit")
        lines.append(f"code: {code}" + (f" {str(commit)[:7]}" if commit else ""))
    locality = _gk_parameter(obj, "locality_verdict")
    if locality:
        lines.append(f"locality: {locality}")
    return lines


def _build_gk_overview(obj: Any, **options: Any) -> Panels:
    """The members a run supports, plus its local state; a missing quantity drops its panel."""
    entries = [("", obj)]
    include = bool(options.get("include_unconverged", False))
    models: list[Any] = []
    for available, build in (
        (_gk_spectrum_available("growth_rate_norm"),
         lambda: _build_gk_growth_rate(entries, _short_labels=True, include_unconverged=include)),
        (_gk_spectrum_available("frequency_norm"),
         lambda: _build_gk_frequency(entries, _short_labels=True, include_unconverged=include)),
        (_gk_flux_spectrum_available("energy"),
         lambda: _gk_flux_builder("energy", r"$Q/Q_{ref}$")(entries, _short_labels=True)),
        (_gk_eigenfunction_available, lambda: _build_gk_eigenfunction(obj)),
    ):
        if available(obj) is None:
            models.append(build())
    # Plots fill a two-row grid column by column; the local state is a full-height
    # column on the right, so its lines have room and no plot is squeezed by text.
    rows = 2 if len(models) > 1 else 1
    plot_cols = -(-len(models) // rows)
    spans = [(i % rows, i // rows, 1, 1) for i in range(len(models))]
    models.append(TextPanel(lines=tuple(_gk_local_state_lines(obj)), title="Local state"))
    spans.append((0, plot_cols, rows, 1))
    r_minor = _get(obj, f"{_GK}.flux_surface.r_minor_norm")
    where = f"r/R0 = {float(r_minor):.3f}" if r_minor is not None else "surface not recorded"
    return Panels(models=tuple(models), nrows=rows, ncols=plot_cols + 1, share_x=False,
                  spans=tuple(spans),
                  suptitle=options.get("title", f"{_gk_label('', obj)} — {where}"))


def _gk_overview_available(obj: Any) -> str | None:
    if not _has(obj, f"{_GK}.flux_surface.r_minor_norm"):
        return f"no {_GK} in this input"
    return None


_GK_COMMON_READS = (
    f"{_GK}.code.name", f"{_GK}.code.commit", f"{_GK}.code.parameters",
    f"{_GK}.model.include_a_field_parallel", f"{_GK}.model.include_b_field_parallel",
    f"{_GK}.flux_surface.r_minor_norm", f"{_GK}.flux_surface.q",
    f"{_GK}.flux_surface.magnetic_shear_r_minor", f"{_GK}.species.{{i}}.charge_norm",
    *(f"{_GK}.species.{{i}}.{key}" for key in ("mass_norm","density_norm","temperature_norm","density_log_gradient_norm","temperature_log_gradient_norm")),
    f"{_GK}.species_all.beta_reference", f"{_GK}.species_all.velocity_tor_norm", f"{_GK}.species_all.shearing_rate_norm",
    f"{_GK}.flux_surface.elongation", f"{_GK}.normalizing_quantities.t_e", f"{_GK}.normalizing_quantities.n_e", f"{_GK}.time",
)
_GK_LINEAR_READS = (
    f"{_GK}.linear.wavevector.{{i}}.binormal_wavevector_norm",
)


def _gk_eigen_reads(leaf: str) -> tuple[str, ...]:
    return (*_GK_COMMON_READS, *_GK_LINEAR_READS,
            f"{_GK}.linear.wavevector.{{i}}.eigenmode.{{j}}.{leaf}",
            f"{_GK}.linear.wavevector.{{i}}.eigenmode.{{j}}.initial_value_run",
            f"{_GK}.linear.wavevector.{{i}}.eigenmode.{{j}}.growth_rate_tolerance")


def _gk_flux_reads(quantity: str) -> tuple[str, ...]:
    return (*_GK_COMMON_READS, f"{_GK}.non_linear.binormal_wavevector_norm",
            f"{_GK}.non_linear.quasi_linear",
            *(f"{_GK}.non_linear.fluxes_2d_k_x_sum.{quantity}_{f}" for f in _GK_FIELDS))


_GK_EIGENFUNCTION_READS = (
    *_GK_COMMON_READS, *_GK_LINEAR_READS,
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.growth_rate_norm",
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.angle_pol",
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.fields.phi_potential_perturbed_norm",
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.code.parameters",
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.initial_value_run",
    f"{_GK}.linear.wavevector.{{i}}.eigenmode.0.growth_rate_tolerance",
)

RECIPES["gyrokinetics_spectrum_growth_rate"] = CallableRecipe(
    builder=_build_gk_growth_rate,
    description="Linear growth rate against k_y from gyrokinetics_local, every eigenmode, "
                "every entry overlaid; entries that are not one comparison are named.",
    available=_gk_spectrum_available("growth_rate_norm"),
    reads=_gk_eigen_reads("growth_rate_norm"),
    backend=NEUTRAL,
    multi_entry=True,
)
RECIPES["gyrokinetics_spectrum_frequency"] = CallableRecipe(
    builder=_build_gk_frequency,
    description="Linear real frequency against k_y from gyrokinetics_local, with the sign "
                "convention each IDS records.",
    available=_gk_spectrum_available("frequency_norm"),
    reads=_gk_eigen_reads("frequency_norm"),
    backend=NEUTRAL,
    multi_entry=True,
)
RECIPES["gyrokinetics_spectrum_energy_flux"] = CallableRecipe(
    builder=_gk_flux_builder("energy", r"$Q/Q_{ref}$"),
    description="ky-resolved energy flux per species from gyrokinetics_local "
                "(non_linear.fluxes_2d_k_x_sum), quasilinear or nonlinear as recorded.",
    available=_gk_flux_spectrum_available("energy"),
    reads=_gk_flux_reads("energy"),
    backend=NEUTRAL,
    multi_entry=True,
)
RECIPES["gyrokinetics_spectrum_particle_flux"] = CallableRecipe(
    builder=_gk_flux_builder("particles", r"$\Gamma/\Gamma_{ref}$"),
    description="ky-resolved particle flux per species from gyrokinetics_local.",
    available=_gk_flux_spectrum_available("particles"),
    reads=_gk_flux_reads("particles"),
    backend=NEUTRAL,
    multi_entry=True,
)
RECIPES["gyrokinetics_profile_eigenfunction"] = CallableRecipe(
    builder=_build_gk_eigenfunction,
    description="phi eigenfunction of the most unstable leading mode against the DD "
                "poloidal angle: magnitude, real and imaginary parts.",
    available=_gk_eigenfunction_available,
    reads=_GK_EIGENFUNCTION_READS,
    backend=NEUTRAL,
)
RECIPES["gyrokinetics_overview"] = CallableRecipe(
    builder=_build_gk_overview,
    description="One local gyrokinetic run: growth rate, frequency, flux spectrum and "
                "eigenfunction where the run carries them, and its local state.",
    available=_gk_overview_available,
    reads=tuple(dict.fromkeys((
        *_gk_eigen_reads("growth_rate_norm"), *_gk_eigen_reads("frequency_norm"),
        *_gk_flux_reads("energy"), *_GK_EIGENFUNCTION_READS,
        f"{_GK}.flux_surface.elongation", f"{_GK}.species_all.beta_reference",
        f"{_GK}.species.{{i}}.density_log_gradient_norm",
        f"{_GK}.species.{{i}}.temperature_log_gradient_norm",
    ))),
    backend=NEUTRAL,
)


# --- turbulent transport from core_transport ---------------------------------

_ANOMALOUS = 6


def _tt_models(obj: Any) -> list[int]:
    return [m for m in range(_count(obj, "core_transport.model"))
            if _get(obj, f"core_transport.model.{m}.identifier.index") == _ANOMALOUS]


def _tt_available(quantity: str):
    def available(obj: Any) -> str | None:
        for m in _tt_models(obj):
            base = f"core_transport.model.{m}.profiles_1d"
            for t in range(_count(obj, base)):
                if _has(obj, f"{base}.{t}.electrons.{quantity}.flux"):
                    return None
        return f"no anomalous (index 6) core_transport model carries electrons.{quantity}.flux"
    return available


def _tt_slice_times(obj: Any, m: int) -> np.ndarray:
    base = f"core_transport.model.{m}.profiles_1d"
    return np.array([_get(obj, f"{base}.{t}.time", np.nan) for t in range(_count(obj, base))],
                    dtype=float)


def _tt_reference_time(entries: Sequence[tuple[str, Any]]) -> float | None:
    """The instant a request without ``time`` means: the first stored slice of the
    first anomalous model, so every other model is matched to it by its own time
    rather than by slice position."""
    for _label, obj in entries:
        for m in _tt_models(obj):
            times = _tt_slice_times(obj, m)
            if times.size:
                return None if np.isnan(times[0]) else float(times[0])
    return None


def _tt_slice(obj: Any, m: int, time: Any, tolerance=None) -> int | None:
    base = f"core_transport.model.{m}.profiles_1d"
    count = _count(obj, base)
    if not count:
        return None
    times = _tt_slice_times(obj, m)
    if time is None and tolerance is None:
        return 0
    from vaft.process.gyrokinetic_comparison import select_time
    return select_time(times, time, tolerance=tolerance)["index"]


def _tt_builder(quantity: str, y_label: str, y_unit: str):
    def builder(entries: Sequence[tuple[str, Any]], **options: Any) -> Profile1D:
        series = []
        # Match slices by time, not by index: with no ``time`` the first model's
        # first slice sets the instant and every model picks its nearest slice.
        time = options.get("time")
        if time is None:
            time = _tt_reference_time(entries)
        slice_times: dict[str, float | None] = {}
        model_metadata = {}
        for label, obj in _labelled(entries):
            for m in _tt_models(obj):
                t = _tt_slice(obj, m, time, options.get("time_tolerance"))
                if t is None:
                    continue
                base = f"core_transport.model.{m}.profiles_1d.{t}"
                rho = _array(obj, f"{base}.grid_flux.rho_tor_norm")
                electrons = _array(obj, f"{base}.electrons.{quantity}.flux")
                if rho is None or electrons is None:
                    continue
                code = _get(obj, f"core_transport.model.{m}.code.name") or f"model {m}"
                from vaft.code.gacode.result_identity import parameters as result_parameters
                identity = result_parameters(_get(obj, f"core_transport.model.{m}.code.parameters")) or {}
                config = identity.get("configuration", {})
                tokens = [str(code)]
                if str(code)=="TGLF" and identity: tokens.append("QL")
                if str(code)=="CGYRO" and "NONLINEAR_FLAG" in config: tokens.append("NL" if config["NONLINEAR_FLAG"] else "linear")
                if "SAT_RULE" in config: tokens.append(f"SAT{int(config['SAT_RULE'])}")
                if "USE_BPER" in config: tokens.append("EM" if config["USE_BPER"] else "ES")
                if "N_FIELD" in config: tokens.append(f"N_FIELD={int(config['N_FIELD'])}")
                if identity.get("realization_id"): tokens.append(str(identity["realization_id"])[:7])
                model_label = " ".join(tokens)
                name = (label if model_label in label else f"{label} ({model_label})") if label else model_label
                stored = _get(obj, f"{base}.time", None)
                slice_times[name] = None if stored is None else float(stored)
                selected_record=next((item for item in identity.get("slices",[]) if item.get("index")==t),{})
                model_metadata[name]={"realization_id":identity.get("realization_id"),
                    "configuration":config,"state_identity":selected_record.get("state_identity"),
                    "state_evidence":selected_record.get("state_evidence","unverified"),
                    "source_runs":[{key:run.get(key) for key in ("local_run_id","radius","grid_index","input_sha256","analysis_identity","averaging_window","selected_window_statistics")}
                                   for run in selected_record.get("local_runs",[])]}
                # one colour per model; electrons solid, ions dashed
                color = palette(sum(1 for item in series if item.label.endswith(' e')))
                series.append(Series(x=rho, y=electrons, label=f"{name} e", style={"color": color}))
                ions = [_array(obj, f"{base}.ion.{i}.{quantity}.flux")
                        for i in range(_count(obj, f"{base}.ion"))]
                if any(v is None or v.shape != rho.shape for v in ions):
                    raise ValueError(f"{name}: incomplete ion flux or incompatible radial grid; cannot form an ion sum")
                if ions:
                    series.append(Series(x=rho, y=np.sum(ions, axis=0), label=f"{name} i",
                                         style={"linestyle": "--", "color": color}))
        if not series:
            raise ValueError(f"no turbulent {quantity} flux profile in this input")
        return Profile1D(
            series=tuple(series), coordinate_label=r"$\rho_{tor,N}$",
            y_label=y_label, y_unit=y_unit,
            title=f"{_FLUX_WORD[quantity]} flux" + (" [nearest time; alignment unverified]" if options.get("time_tolerance") is None else ""),
            metadata={"time": time, "slice_time": slice_times, "models": model_metadata,
                      "time_tolerance": options.get("time_tolerance"),
                      "time_qualification": "unverified" if options.get("time_tolerance") is None else "matched",
                      "delta_time": {k: None if v is None or time is None else v-float(time) for k,v in slice_times.items()}},
        )
    return builder


def _tt_reads(quantity: str) -> tuple[str, ...]:
    base = "core_transport.model.{i}"
    return (f"{base}.identifier.index", f"{base}.code.name", f"{base}.code.parameters",
            f"{base}.profiles_1d.{{j}}.time", f"{base}.profiles_1d.{{j}}.grid_flux.rho_tor_norm",
            f"{base}.profiles_1d.{{j}}.electrons.{quantity}.flux",
            f"{base}.profiles_1d.{{j}}.ion.{{k}}.{quantity}.flux")


RECIPES["turbulent_transport_profile_energy_flux"] = CallableRecipe(
    builder=_tt_builder("energy", "energy flux", "W.m^-2"),
    description="Turbulent electron and ion energy flux against rho_tor_norm, one series "
                "pair per anomalous core_transport model and entry.",
    available=_tt_available("energy"),
    reads=_tt_reads("energy"),
    backend=NEUTRAL,
    multi_entry=True,
    time_axis=OWN_TIME,
)
RECIPES["turbulent_transport_profile_particle_flux"] = CallableRecipe(
    builder=_tt_builder("particles", "particle flux", "m^-2.s^-1"),
    description="Turbulent electron and ion particle flux against rho_tor_norm.",
    available=_tt_available("particles"),
    reads=_tt_reads("particles"),
    backend=NEUTRAL,
    multi_entry=True,
    time_axis=OWN_TIME,
)
RECIPES["turbulent_transport_overview"] = PanelRecipe(
    members=("turbulent_transport_profile_energy_flux", "turbulent_transport_profile_particle_flux"),
    ncols=2,
    share_x=True,
    suptitle="Turbulent transport (core_transport, anomalous models)",
)


# --- transport hierarchy: classical, neoclassical, turbulent on one axis -------
#
# One series per core_transport model entry of one state. The family comes from
# the DD identifier (5 neoclassical, 6 anomalous) or VAFT's private classical
# entry (-1 named "classical"); closed forms are told from solvers by code.name.

_TH_FAMILIES = {-1: "classical", 5: "neoclassical", 6: "turbulent"}
_TH_COLOURS = {"classical": 0, "neoclassical": 1, "turbulent": 3}
_TH_CLOSED_FORM = {
    "vaft.process.transport_state.classical_heat_fluxes": "Braginskii",
    "vaft.process.transport_state.chang_hinton_heat_flux": "Chang-Hinton",
}
_TH_MARKERS = {"NEO": "o", "TGLF": "s", "CGYRO": "D"}
#: Default slice-matching window: the campaign's EFIT-to-profiles pairing (0.5 ms).
_TH_TIME_TOLERANCE_S = 5e-4


def _th_models(obj: Any) -> list[tuple[int, str]]:
    found = []
    for m in range(_count(obj, "core_transport.model")):
        index = _get(obj, f"core_transport.model.{m}.identifier.index")
        try:
            index = int(index)
        except (TypeError, ValueError):
            continue
        if index == -1 and _get(obj, f"core_transport.model.{m}.identifier.name") != "classical":
            continue  # a private -1 that is not VAFT's classical entry
        if index in _TH_FAMILIES:
            found.append((m, _TH_FAMILIES[index]))
    return found


def _th_main_ion(obj: Any, base: str) -> int | None:
    """The lowest positive charge among the slice's ions (ion.0 when none is stated)."""
    count = _count(obj, f"{base}.ion")
    if not count:
        return None
    charges = []
    for k in range(count):
        z = _get(obj, f"{base}.ion.{k}.z_ion", None)
        charges.append(np.inf if z is None else float(np.ravel(z)[0]))
    return int(np.argmin(charges)) if np.isfinite(min(charges)) else 0


def _th_available(channel: str):
    def available(obj: Any) -> str | None:
        families = set()
        for m, family in _th_models(obj):
            base = f"core_transport.model.{m}.profiles_1d"
            for t in range(_count(obj, base)):
                ion = None if channel == "electrons" else _th_main_ion(obj, f"{base}.{t}")
                if channel != "electrons" and ion is None:
                    continue
                path = (f"{base}.{t}.electrons.energy.flux" if channel == "electrons"
                        else f"{base}.{t}.ion.{ion}.energy.flux")
                if _has(obj, path):
                    families.add(family)
        if not families:
            return (f"no classical (-1), neoclassical (5) or anomalous (6) core_transport model "
                    f"carries a {'electron' if channel == 'electrons' else 'main-ion'} energy flux")
        return None
    return available


def _th_label(obj: Any, m: int, family: str) -> tuple[str, bool, str]:
    """``(label, closed_form, code)`` for one model entry."""
    code = str(_get(obj, f"core_transport.model.{m}.code.name") or f"model {m}")
    if code in _TH_CLOSED_FORM:
        return f"{family}: {_TH_CLOSED_FORM[code]}", True, code
    tokens = [code]
    if family == "turbulent":
        from vaft.code.gacode.result_identity import parameters as result_parameters
        identity = result_parameters(_get(obj, f"core_transport.model.{m}.code.parameters")) or {}
        config = identity.get("configuration", {}) or {}
        if "SAT_RULE" in config:
            tokens.append(f"SAT{int(config['SAT_RULE'])}")
        if "USE_BPER" in config:
            tokens.append("EM" if config["USE_BPER"] else "ES")
    return f"{family}: {' '.join(tokens)}", False, code


def _th_builder(channel: str):
    word = "electron" if channel == "electrons" else "main-ion"

    def builder(entries: Sequence[tuple[str, Any]], **options: Any) -> Profile1D:
        time = options.get("time")
        tolerance = options.get("time_tolerance")
        tolerance = _TH_TIME_TOLERANCE_S if tolerance is None else float(tolerance)
        labelled = _labelled(entries)
        if time is None:
            for _label, obj in labelled:
                for m, _family in _th_models(obj):
                    stored = _get(obj, f"core_transport.model.{m}.profiles_1d.0.time", None)
                    if stored is not None:
                        time = float(stored)
                        break
                if time is not None:
                    break
        series, models, unmatched = [], {}, {}
        for entry_label, obj in labelled:
            for m, family in sorted(_th_models(obj), key=lambda item: list(_TH_COLOURS).index(item[1])):
                label, closed_form, code = _th_label(obj, m, family)
                if entry_label:
                    label = f"{entry_label} {label}"
                if label in models or label in unmatched:
                    # Two entries the label cannot tell apart (other settings differ):
                    # never let the second overwrite the first's metadata.
                    label = f"{label} [model {m}]"
                base = f"core_transport.model.{m}.profiles_1d"
                times = np.array([_get(obj, f"{base}.{t}.time", np.nan)
                                  for t in range(_count(obj, base))], dtype=float)
                matches = (np.flatnonzero(np.abs(times - time) <= tolerance)
                           if time is not None else np.array([], dtype=int))
                if matches.size != 1:
                    unmatched[label] = ("no slice" if matches.size == 0 else "several slices") + \
                        f" within {tolerance:g} s of {time}"
                    continue
                t = int(matches[0])
                profile = f"{base}.{t}"
                rho = _array(obj, f"{profile}.grid_flux.rho_tor_norm")
                ion = None
                if channel == "electrons":
                    y = _array(obj, f"{profile}.electrons.energy.flux")
                else:
                    ion = _th_main_ion(obj, profile)
                    y = None if ion is None else _array(obj, f"{profile}.ion.{ion}.energy.flux")
                if rho is None or y is None:
                    continue
                if rho.shape != y.shape:
                    raise ValueError(f"{label}: energy flux and grid_flux differ in shape")
                colour = palette(_TH_COLOURS[family])
                if closed_form:
                    style = {"color": colour, "linestyle": "-", "linewidth": 1.8}
                else:
                    style = {"color": colour, "linestyle": "none",
                             "marker": _TH_MARKERS.get(code, "^"), "markersize": 6.5,
                             "markeredgecolor": "white", "markeredgewidth": 0.6, "zorder": 3}
                series.append(Series(x=rho, y=y, label=label, style=style))
                models[label] = {
                    "family": family, "identifier_index": int(_get(obj, f"core_transport.model.{m}.identifier.index")),
                    "code": code, "closed_form": closed_form, "model_index": m, "slice_index": t,
                    "slice_time": float(times[t]), "surfaces": int(rho.size),
                    "ion": None if ion is None else {
                        "index": ion, "z_ion": _get(obj, f"{profile}.ion.{ion}.z_ion", None)},
                    "flux_multiplier": _get(obj, f"core_transport.model.{m}.flux_multiplier", None),
                }
        if not series:
            raise ValueError(f"no {word} energy flux from a classical, neoclassical or turbulent model "
                             "at the requested time")
        magnitudes = np.concatenate([np.abs(item.y[np.isfinite(item.y)]) for item in series])
        peak = float(magnitudes.max()) if magnitudes.size else 0.0
        # Four decades of logarithmic range below the peak; linear (and signed) beneath.
        linthresh = 10.0 ** np.floor(np.log10(peak * 1e-4)) if peak > 0 else 1.0
        return Profile1D(
            series=tuple(series), coordinate_label=r"$\rho_{tor,N}$",
            y_label=f"{word} energy flux", y_unit="W.m^-2",
            title=f"{word.capitalize()} energy flux",
            metadata={"time": time, "time_tolerance": tolerance, "models": models,
                      "unmatched": unmatched,
                      "y_scale": {"scale": "symlog", "linthresh": float(linthresh)}},
        )
    return builder


def _th_reads(channel: str) -> tuple[str, ...]:
    base = "core_transport.model.{i}"
    flux = ((f"{base}.profiles_1d.{{j}}.electrons.energy.flux",) if channel == "electrons" else
            (f"{base}.profiles_1d.{{j}}.ion.{{k}}.energy.flux", f"{base}.profiles_1d.{{j}}.ion.{{k}}.z_ion"))
    return (f"{base}.identifier.index", f"{base}.identifier.name", f"{base}.code.name",
            f"{base}.code.parameters", f"{base}.flux_multiplier", f"{base}.profiles_1d.{{j}}.time",
            f"{base}.profiles_1d.{{j}}.grid_flux.rho_tor_norm", *flux)


RECIPES["transport_hierarchy_profile_electron_energy_flux"] = CallableRecipe(
    builder=_th_builder("electrons"),
    description="Classical, neoclassical and turbulent electron energy flux of one state against "
                "rho_tor_norm; closed forms as lines, solver surfaces as markers.",
    available=_th_available("electrons"),
    reads=_th_reads("electrons"),
    backend=NEUTRAL,
    multi_entry=True,
    time_axis=OWN_TIME,
)
RECIPES["transport_hierarchy_profile_ion_energy_flux"] = CallableRecipe(
    builder=_th_builder("ions"),
    description="Classical, neoclassical and turbulent main-ion energy flux of one state against "
                "rho_tor_norm; closed forms as lines, solver surfaces as markers.",
    available=_th_available("ions"),
    reads=_th_reads("ions"),
    backend=NEUTRAL,
    multi_entry=True,
    time_axis=OWN_TIME,
)
RECIPES["transport_hierarchy_overview"] = PanelRecipe(
    members=("transport_hierarchy_profile_electron_energy_flux",
             "transport_hierarchy_profile_ion_energy_flux"),
    ncols=2,
    share_x=True,
    suptitle="Classical, neoclassical and turbulent transport",
)
RECIPES["machine_geometry_poloidal"] = CallableRecipe(
    builder=_build_machine_poloidal,
    description="Wall, coils, passive structure and diagnostic positions; equilibrium_section selects the same-shot EFIT section.",
    reads=(*_WALL_LIMITER_READS, *_PF_PASSIVE_READS, *_PF_COIL_READS, *_COIL_3D_READS, "pf_active.coil.{i}.element.{j}.geometry.geometry_type", "pf_passive.loop.{i}.element.{j}.geometry.geometry_type", *_geometry_reads("magnetics_geometry_poloidal", "thomson_scattering_geometry_poloidal", "charge_exchange_geometry_poloidal"), *_topview_reads(), *_EQUILIBRIUM_SLICE_READS, *_EFIT_CONSTRAINT_READS),
    backend=NEUTRAL,
)
RECIPES["equilibrium_geometry_topview"] = CallableRecipe(
    builder=_build_equilibrium_topview,
    description="Plasma inboard/outboard extent projected into the top view.",
    reads=("equilibrium.time_slice.{i}.boundary.outline.r",),
    backend=NEUTRAL,
)
RECIPES["machine_geometry_topview"] = CallableRecipe(
    builder=_build_machine_topview,
    description="Plasma extent plus launcher and antenna positions in the top view.",
    reads=(*_WALL_LIMITER_READS, *_WALL_VESSEL_READS, *_COIL_3D_READS, "equilibrium.time_slice.{i}.boundary.outline.r", "lh_antennas.antenna.{i}.position.r.data", "lh_antennas.antenna.{i}.position.phi.data", "pellets.time_slice.{i}.pellet.{j}.path_geometry.first_point.r", "pellets.time_slice.{i}.pellet.{j}.path_geometry.first_point.phi", *_topview_reads()),
    backend=NEUTRAL,
)
RECIPES["nbi_geometry_topview"] = CallableRecipe(
    builder=_build_nbi_topview, reads=_NBI_TOPVIEW_READS, backend=NEUTRAL,
)
RECIPES["equilibrium_field_psi_vacuum"] = CallableRecipe(
    builder=_build_vacuum_psi,
    description="Vacuum flux map from the PF currents via vaft.omas.compute_null_ods.",
    reads=("pf_active", "pf_passive", "wall", "equilibrium", "dataset_description", "em_coupling.mutual_passive_active", "em_coupling.mutual_passive_passive", "em_coupling.code.parameters", "em_coupling.ids_properties.comment", *_ONSET_READS),
    backend=OMAS_BOUND,
    reason='compute_null_ods writes eddy currents into a private copy of pf_active/pf_passive/wall/equilibrium (_isolated_copy)',
)
RECIPES["vacuum_field"] = CallableRecipe(
    builder=_build_vacuum_field,
    description="Flux, |B_p|, the decay index, |E_phi|, the breakdown figure of "
                "merit or the Lloyd margin from one cached vacuum-field evaluation.",
    reads=("pf_active", "pf_passive", "wall", "equilibrium", "tf", "barometry", "dataset_description", "em_coupling.mutual_passive_active", "em_coupling.mutual_passive_passive", "em_coupling.code.parameters", "em_coupling.ids_properties.comment", *_ONSET_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_vacuum_field_map subscripts a private copy of pf_active/pf_passive/wall/equilibrium/tf/barometry (_isolated_copy); barometry supplies the fill pressure for field="lloyd_margin"',
)
RECIPES["startup_proxies_time"] = CallableRecipe(
    builder=_build_startup_proxies_time,
    description="Vacuum B_Z, loop voltage and decay index at one point against time, "
                "every entry overlaid, breakdown onsets marked.",
    reads=("pf_active", "pf_passive", "wall", "equilibrium", "tf", "barometry", "dataset_description", "em_coupling.mutual_passive_active", "em_coupling.mutual_passive_passive", "em_coupling.code.parameters", "em_coupling.ids_properties.comment", *_ONSET_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_startup_proxies_ods solves and stores the vessel currents on a private copy of pf_active/pf_passive/wall/equilibrium/tf (_isolated_copy)',
    multi_entry=True,
    windowed=True,
)
RECIPES["vacuum_field_midplane"] = CallableRecipe(
    builder=_build_vacuum_field_midplane,
    description="One vacuum startup quantity along the Z = 0 row of the vacuum map, "
                "with its empirical thresholds and the ECR radius.",
    reads=RECIPES["startup_proxies_time"].reads,
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_vacuum_midplane_profiles_ods subscripts a private copy of pf_active/pf_passive/wall/equilibrium/tf/barometry (_isolated_copy)',
)
RECIPES["electron_temperature_field"] = CallableRecipe(
    builder=lambda ods, **options: _build_core_profile_field(
        ods, **{**options, "quantity": "temperature"}
    ),
    description="Electron temperature mapped onto the poloidal plane.",
    reads=_core_profile_field_reads("temperature"),
    backend=NEUTRAL,
)
RECIPES["electron_density_field"] = CallableRecipe(
    builder=lambda ods, **options: _build_core_profile_field(
        ods, **{**options, "quantity": "density"}
    ),
    description="Electron density mapped onto the poloidal plane.",
    reads=_core_profile_field_reads("density"),
    backend=NEUTRAL,
)


def _nearest_time_index(
    reference: np.ndarray, target: float, tolerance: float
) -> int | None:
    # A slice without a stored time is NaN and never matches (issue #2270);
    # argmin would stop on the first NaN and hide every real match.
    distance = np.abs(reference - target)
    if not np.any(np.isfinite(distance)):
        return None
    index = int(np.nanargmin(distance))
    return index if distance[index] <= tolerance else None


def _build_power_balance(ods: Any, **_: Any) -> Panels:
    """The five-panel power-balance figure computed by ``compute_power_balance``.

    Mirrors ``vaft.plot.time.time_power_balance``: dW_th/dt, dW_mag,p/dt,
    input/ohmic power, loss decomposition, and radiation decomposition -- not
    just the inputs to that computation.
    """
    from vaft.omas.formula_wrapper import (
        compute_bremsstrahlung_power,
        compute_power_balance,
    )

    try:
        power_balance = compute_power_balance(ods)
    except Exception as exc:
        raise ValueError(f"failed to compute power balance: {exc}") from exc

    t = np.asarray(power_balance["time"], dtype=float)
    if t.size == 0:
        raise ValueError("compute_power_balance returned no time points")

    dW_thdt = np.asarray(power_balance.get("dWdt", np.zeros_like(t)), dtype=float)
    V_ind = np.asarray(power_balance.get("V_ind", np.full_like(t, np.nan)), dtype=float)

    eq_count = _count(ods, "equilibrium.time_slice")
    eq_times = np.asarray(
        [
            float(_get(ods, f"equilibrium.time_slice.{i}.time", np.nan))
            for i in range(eq_count)
        ],
        dtype=float,
    )
    eq_ip = np.asarray(
        [
            float(_get(ods, f"equilibrium.time_slice.{i}.global_quantities.ip", np.nan))
            for i in range(eq_count)
        ],
        dtype=float,
    )

    # Robust time-matching tolerance for equilibrium/core_profiles links.
    tolerance = 1e-4
    if t.size > 1:
        diffs = np.diff(np.sort(t))
        finite = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        if finite.size:
            tolerance = max(tolerance, 0.1 * float(np.min(finite)))

    ip_matched = np.full_like(t, np.nan, dtype=float)
    for i, tt in enumerate(t):
        index = _nearest_time_index(eq_times, tt, tolerance)
        if index is not None:
            ip_matched[i] = eq_ip[index]
    dW_magdt = V_ind * ip_matched

    P_in = np.asarray(power_balance.get("P_heat", np.zeros_like(t)), dtype=float)
    P_ohm = np.asarray(
        power_balance.get(
            "P_ohm_diss", power_balance.get("P_ohm_flux", np.zeros_like(t))
        ),
        dtype=float,
    )

    P_rad = np.asarray(power_balance.get("P_rad", np.zeros_like(t)), dtype=float)
    P_trans = np.asarray(
        power_balance.get("P_trans", power_balance.get("P_loss", np.zeros_like(t))),
        dtype=float,
    )
    P_loss = np.asarray(power_balance.get("P_loss_total", P_rad + P_trans), dtype=float)

    P_line = np.asarray(
        power_balance.get("P_rad_line", np.full_like(P_rad, np.nan)), dtype=float
    )
    P_Br = np.asarray(
        power_balance.get("P_Br", np.full_like(P_rad, np.nan)), dtype=float
    )
    if np.all(~np.isfinite(P_Br)):
        P_Br = np.full_like(P_rad, np.nan, dtype=float)
        cp_count = _count(ods, "core_profiles.profiles_1d")
        if cp_count:
            cp_times = np.asarray(
                [
                    float(_get(ods, f"core_profiles.profiles_1d.{i}.time", np.nan))
                    for i in range(cp_count)
                ],
                dtype=float,
            )
            for i, tt in enumerate(t):
                index = _nearest_time_index(cp_times, tt, tolerance)
                if index is None:
                    continue
                try:
                    _, p_br_electron = compute_bremsstrahlung_power(
                        ods, time_slice=int(index)
                    )
                    P_Br[i] = float(p_br_electron)
                except Exception:
                    # Keep the figure robust when a few slices fail.
                    P_Br[i] = np.nan

    P_sync = np.asarray(
        power_balance.get("P_sync", np.full_like(P_rad, np.nan)), dtype=float
    )
    if np.all(~np.isfinite(P_sync)):
        # No direct synchrotron model in this pipeline yet; use the residual.
        # Where P_Br or P_line is unknown the residual is unknown too: counting
        # a missing term as 0 used to hand it to "synchrotron" (issue #2270).
        P_sync = P_rad - P_line - P_Br

    def _panel(traces: list[Series], title: str = "") -> LineSeries:
        return LineSeries(
            series=tuple(traces),
            x_label="Time",
            x_unit="s",
            y_label="",
            y_unit="W",
            title=title,
        )

    panels = (
        _panel([Series(x=t, y=dW_thdt, label="dW_th/dt")]),
        _panel([Series(x=t, y=dW_magdt, label="dW_mag,p/dt")]),
        _panel(
            [Series(x=t, y=P_in, label="P_in"), Series(x=t, y=P_ohm, label="P_ohm")]
        ),
        _panel(
            [
                Series(x=t, y=P_loss, label="P_loss"),
                Series(x=t, y=P_trans, label="P_trans"),
                Series(x=t, y=P_rad, label="P_rad"),
            ]
        ),
        _panel(
            [
                Series(x=t, y=P_rad, label="P_rad"),
                Series(x=t, y=P_Br, label="P_Br"),
                Series(x=t, y=P_sync, label="P_sync"),
                Series(x=t, y=P_line, label="P_line"),
            ]
        ),
    )
    return Panels(models=panels, ncols=1, share_x=True, suptitle="Power Balance")


RECIPES["summary_time_power_balance"] = CallableRecipe(
    builder=_build_power_balance,
    description="Power-balance terms computed by vaft.omas.compute_power_balance.",
    reads=(*_EQUILIBRIUM_SLICE_READS, "equilibrium.time_slice.{i}.global_quantities.volume", "equilibrium.time_slice.{i}.global_quantities.energy_mhd", "equilibrium.time_slice.{i}.profiles_1d.j_tor", "core_profiles.time", "core_profiles.profiles_1d.{i}.time", "core_profiles.profiles_1d.{i}.grid.rho_tor_norm", "core_profiles.profiles_1d.{i}.electrons.temperature", "core_profiles.profiles_1d.{i}.electrons.density", "core_profiles.profiles_1d.{i}.ion.{j}.label", "core_profiles.profiles_1d.{i}.zeff", "core_profiles.profiles_1d.{i}.j_ohmic", "core_profiles.profiles_1d.{i}.conductivity_parallel", "summary.time", "summary.global_quantities.power_radiated.value", "summary.global_quantities.energy_thermal.value", "equilibrium.time_slice.{i}.boundary.minor_radius", "equilibrium.time_slice.{i}.global_quantities.li_3", "tf.r0", *_WALL_LIMITER_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.formula_wrapper.compute_power_balance and compute_bremsstrahlung_power subscript the ODS and build a scratch ODS',
)


#: Conductivity models the resistive Z_eff view offers.
ZEFF_CONDUCTIVITY_MODELS = ("redl", "sauter", "spitzer_nrl")

#: Read because the Romero helper and the geometry trace copy whole IDSs
#: (equilibrium, tf, wall) onto a scratch ODS before deriving li_3 and <B^2>.
_RESISTIVE_ZEFF_COPY_READS = (
    "equilibrium.time_slice.{i}.boundary.minor_radius",
    "equilibrium.time_slice.{i}.constraints.b_field_tor_vacuum_r.measured",
    "equilibrium.time_slice.{i}.constraints.b_field_tor_vacuum_r.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.chi_squared",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.measured",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.reconstructed",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.source",
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.weight",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.chi_squared",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.measured",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.reconstructed",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.weight",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.chi_squared",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.measured",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.reconstructed",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.source",
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.weight",
    "equilibrium.time_slice.{i}.constraints.ip.chi_squared",
    "equilibrium.time_slice.{i}.constraints.ip.measured",
    "equilibrium.time_slice.{i}.constraints.ip.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.ip.reconstructed",
    "equilibrium.time_slice.{i}.constraints.ip.weight",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.chi_squared",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.measured",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.measured_error_upper",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.reconstructed",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.source",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.weight",
    "equilibrium.time_slice.{i}.profiles_1d.b_field_max",
    "equilibrium.time_slice.{i}.profiles_1d.b_field_min",
    "equilibrium.time_slice.{i}.profiles_1d.darea_dpsi",
    "equilibrium.time_slice.{i}.profiles_1d.dvolume_dpsi",
    "equilibrium.time_slice.{i}.profiles_1d.elongation",
    "equilibrium.time_slice.{i}.profiles_1d.gm8",
    "equilibrium.time_slice.{i}.profiles_1d.gm9",
    "equilibrium.time_slice.{i}.profiles_1d.surface",
    "equilibrium.time_slice.{i}.profiles_1d.triangularity_lower",
    "equilibrium.time_slice.{i}.profiles_1d.triangularity_upper",
    "tf.b_field_tor_vacuum_r.data",
    "tf.b_field_tor_vacuum_r.time",
    "tf.coil.{i}.current.data",
    "tf.coil.{i}.current.time",
    "tf.ids_properties.comment",
    "tf.ids_properties.homogeneous_time",
    "tf.time",
    "wall.description_2d.{i}.limiter.type.description",
    "wall.description_2d.{i}.limiter.type.index",
    "wall.description_2d.{i}.limiter.type.name",
    "wall.description_2d.{i}.limiter.unit.{j}.closed",
    "wall.description_2d.{i}.limiter.unit.{j}.name",
    "wall.description_2d.{i}.type.description",
    "wall.description_2d.{i}.type.index",
    "wall.description_2d.{i}.type.name",
    "wall.ids_properties.comment",
    "wall.ids_properties.homogeneous_time",
)

#: The stated assumptions of the resistive Z_eff view; shown in its title.
_ZEFF_BOUNDS = (1.0, 8.0)


def _build_resistive_zeff(ods: Any, **options: Any) -> Panels:
    """Romero voltages, observed vs model R_p, and the resistive Z_eff history.

    The Z_eff panel draws the window estimate (one scalar) as a
    line across its window with dashed +/- 1 sigma, and the per-slice
    solutions as markers labelled a diagnostic -- never as the result.
    """
    from vaft.omas.resistive_zeff import compute_resistive_zeff_ods
    from vaft.process.resistive_zeff import Smoothing, model_resistance

    model = options.get("conductivity_model") or "redl"
    if model not in ZEFF_CONDUCTIVITY_MODELS:
        raise ValueError(f"conductivity_model must be one of {ZEFF_CONDUCTIVITY_MODELS}; got {model!r}")
    window = _range_option(options, "time_range")
    try:
        result = compute_resistive_zeff_ods(
            ods, time_range=window, model=model, ln_lambda="sauter", bounds=_ZEFF_BOUNDS,
            I_ni=0.0, smoothing=Smoothing("none"),
        )
    except (KeyError, IndexError) as exc:
        raise ValueError(f"resistive Z_eff needs a multi-slice equilibrium: {exc}") from exc
    inference = result["inference"]
    if inference is None:
        reasons = "; ".join(reason for _, reason in result["skipped"]) or "no core_profiles slice"
        raise ValueError(f"no electron profiles at an equilibrium time in the window ({reasons})")

    obs = result["observed"]
    t = obs.time
    micro = 1e6
    voltages = LineSeries(
        series=(Series(x=t, y=obs.V_B, label="V_B (boundary)"),
                Series(x=t, y=obs.V_I, label="V_I (inductive)"),
                Series(x=t, y=obs.V_R, label="V_R = V_B - V_I")),
        x_label="Time", x_unit="s", y_label="Voltage", y_unit="V",
    )
    estimate = inference.estimate
    state_t = np.asarray([s.time for s in result["states"]], dtype=float)
    traces = [Series(x=t, y=obs.R_p * micro, label="R_p observed",
                     style={"color": "role:measured"})]
    if estimate["zeff"] is not None:
        r_model = np.asarray([model_resistance(s, estimate["zeff"], model=model,
                                               ln_lambda="sauter").R_p for s in result["states"]])
        order = np.argsort(state_t)
        traces.append(Series(x=state_t[order], y=r_model[order] * micro,
                             label=f"R_p model ({model}, Z = {estimate['zeff']:.2f})",
                             style={"marker": "s", "linestyle": "none",
                                    "color": "role:reconstructed"}))
    resistance = LineSeries(series=tuple(traces), x_label="Time", x_unit="s",
                            y_label="Plasma resistance", y_unit="uOhm")

    per = result["per_slice"]
    z_traces = [Series(x=per["time"], y=per["zeff"], label="per slice (diagnostic)",
                       style={"marker": "o", "linestyle": "none", "color": "emphasis:medium"})]
    if estimate["zeff"] is not None:
        span = np.asarray(inference.time_window, dtype=float)
        z = float(estimate["zeff"])
        z_traces.insert(0, Series(x=span, y=np.full(2, z),
                                  label=f"window estimate ({inference.status})",
                                  style={"color": "role:reconstructed"}))
        sigma = estimate.get("uncertainty")
        if sigma:
            for sign in (1.0, -1.0):
                z_traces.insert(1, Series(x=span, y=np.full(2, z + sign * float(sigma)),
                                          label="+/- 1 sigma" if sign > 0 else "",
                                          style={"linestyle": "--",
                                                 "color": "role:reconstructed"}))
    shown = [float(v) for series in z_traces for v in np.asarray(series.y) if np.isfinite(v)]
    top = min(_ZEFF_BOUNDS[1], max([3.0, *shown]) * 1.15) + 0.2
    zeff_panel = LineSeries(series=tuple(z_traces), x_label="Time", x_unit="s",
                            y_label="Z_eff (resistive)", y_unit="",
                            y_limits=(_ZEFF_BOUNDS[0] - 0.2, top),
                            # Every stated assumption of the estimate, the
                            # smoothing included: it moves dL_i/dt and V_R,
                            # so a reader comparing with build_zeff.py or a
                            # smoothed re-analysis must see it.
                            title=(f"I_ni = 0, no bootstrap, bounds "
                                   f"{_ZEFF_BOUNDS[0]:g}-{_ZEFF_BOUNDS[1]:g}, "
                                   f"smoothing {obs.provenance['smoothing']}"))
    return Panels(
        models=(voltages, resistance, zeff_panel), ncols=1, share_x=True,
        suptitle=f"Resistive Z_eff, model-inferred ({model})",
    )


RECIPES["summary_time_resistive_zeff"] = CallableRecipe(
    builder=_build_resistive_zeff,
    description="Resistive Z_eff from Romero's transformer balance and a parallel conductivity model (#1214).",
    reads=(*_EQUILIBRIUM_SLICE_READS,
           "equilibrium.time_slice.{i}.global_quantities.li_3",
           "equilibrium.time_slice.{i}.profiles_1d.gm1", "equilibrium.time_slice.{i}.profiles_1d.gm5",
           "equilibrium.time_slice.{i}.profiles_1d.trapped_fraction",
           "core_profiles.time", "core_profiles.profiles_1d.{i}.time",
           "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
           "core_profiles.profiles_1d.{i}.electrons.temperature",
           "core_profiles.profiles_1d.{i}.electrons.density",
           "core_profiles.profiles_1d.{i}.electrons.density_thermal",
           "tf.r0", *_WALL_LIMITER_READS, *_RESISTIVE_ZEFF_COPY_READS),
    backend=OMAS_BOUND,
    reason="vaft.omas.resistive_zeff.compute_resistive_zeff_ods subscripts the ODS and traces geometry on a scratch ODS",
    windowed=True,
)


# ---------------------------------------------------------------------------
# Impurity composition and the radial Z_eff
#
# Two questions, kept apart: what Z_eff(rho) the ODS stores and on what
# authority (core_profiles_profile_zeff), and what the slice's own T_e, n_e
# imply for a stated elemental composition through atomic-data charge states
# (impurity_profile_composition, impurity_profile_charge_state_fraction).
# The second is a model and is titled as one; neither presents an assumed or
# derived value as a measurement.
# ---------------------------------------------------------------------------

#: The normalizations the composition view draws:
#: :data:`vaft.process.impurity.NORMALIZATIONS` without ``resistive_closure``,
#: which needs a resistive target and its projection, neither of which the
#: slice holds.
IMPURITY_NORMALIZATIONS = ("ne_weighted_mean", "axis", "fixed")
#: Charge-state models of :func:`vaft.process.impurity.resolve_radial_composition`.
IMPURITY_IONIZATIONS = ("coronal", "transient")
#: How far apart a core_profiles and an equilibrium slice may be and still be
#: paired for the volume weights [s] -- the resolver's own tolerance.
_IMPURITY_SLICE_TOLERANCE = 5e-4

_CORE_PROFILES_SLICE_READS = (
    "core_profiles.time", "core_profiles.profiles_1d.{i}.time",
    "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
)
_ZEFF_PROFILE_READS = (
    *_CORE_PROFILES_SLICE_READS,
    "core_profiles.profiles_1d.{i}.zeff",
    "core_profiles.profiles_1d.{i}.zeff_fit.parameters",
)
_IMPURITY_COMPOSITION_READS = (
    *_ZEFF_PROFILE_READS,
    "core_profiles.profiles_1d.{i}.electrons.temperature",
    "core_profiles.profiles_1d.{i}.electrons.density_thermal",
    "core_profiles.profiles_1d.{i}.electrons.density",
    "equilibrium.time", "equilibrium.time_slice.{i}.time",
    "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
    "equilibrium.time_slice.{i}.profiles_1d.volume",
    *_ONSET_READS,
)

#: How a stored Z_eff is labelled, by the ``origin`` its ``zeff_fit.parameters``
#: record states (:func:`vaft.process.impurity.composition_record_origin`).
_ZEFF_ORIGIN_LABELS = {
    "measured": ("measured", {"color": "role:measured"}),
    "assumed": ("assumed, not measured", {"color": "role:reconstructed", "linestyle": "--"}),
    "derived": ("derived, not measured", {"color": "role:reconstructed"}),
    "inferred": ("inferred, not measured", {"color": "role:reconstructed"}),
    "unknown": ("unrecognised origin", {"color": "emphasis:medium", "linestyle": "--"}),
    None: ("origin not recorded", {"color": "emphasis:medium", "linestyle": "--"}),
}


def _core_profiles_slice(ods: Any, options: Mapping[str, Any], qualifies: Any = None) -> tuple[int, str, float]:
    """``(index, base path, time)`` of the core_profiles slice ``time_slice=`` names.

    Without one, the first slice ``qualifies(ods, base)`` accepts -- the slice
    the recipe's ``available`` predicate found -- else slice 0.
    """
    total = _count(ods, "core_profiles.profiles_1d")
    raw = options.get("time_slice")
    index = 0 if raw is None else int(raw)
    if raw is None and qualifies is not None:
        index = next((i for i in range(total) if qualifies(ods, f"core_profiles.profiles_1d.{i}")), 0)
    if not 0 <= index < total:
        raise ValueError(f"time_slice={raw!r} is outside the {total} stored core_profiles slices")
    times = slice_times(ods, "core_profiles.profiles_1d")
    return index, f"core_profiles.profiles_1d.{index}", float(times[index])


def _slice_title_time(t: float) -> str:
    return f"t = {t * 1e3:.2f} ms" if np.isfinite(t) else "slice time not stored"


def _record_field(record: Any, key: str) -> str:
    """One ``key=value`` field of a ``*_fit.parameters`` record, ``""`` when absent."""
    for part in str(record or "").replace("\n", ";").split(";"):
        name, sep, value = part.partition("=")
        if sep and name.strip().lower() == key:
            return value.strip()
    return ""


def _stored_zeff(ods: Any, base: str) -> tuple[np.ndarray, np.ndarray, str | None, Any] | None:
    """``(rho, zeff, origin, record)`` the slice stores, or ``None`` without a usable one."""
    from vaft.process.impurity import composition_record_origin

    zeff = _array(ods, f"{base}.zeff")
    rho = _array(ods, f"{base}.grid.rho_tor_norm")
    if zeff is None or rho is None or zeff.shape != rho.shape:
        return None
    record = _get(ods, f"{base}.zeff_fit.parameters")
    return rho, zeff, composition_record_origin(record), record


def _has_stored_zeff(ods: Any, base: str) -> bool:
    return _stored_zeff(ods, base) is not None


def _zeff_profile_available(ods: Any) -> str | None:
    """Why no slice can draw its stored Z_eff (zeff on its own rho grid), or ``None``."""
    for index in range(_count(ods, "core_profiles.profiles_1d")):
        if _has_stored_zeff(ods, f"core_profiles.profiles_1d.{index}"):
            return None
    return "core_profiles.profiles_1d.{i}.zeff on a grid.rho_tor_norm of the same length"


def _build_zeff_profile(ods: Any, **options: Any) -> Profile1D:
    """The Z_eff(rho) a core_profiles slice stores, labelled by the origin its record states.

    The label comes from ``zeff_fit.parameters`` (``origin=...; method=...``,
    the grammar of :func:`vaft.process.impurity.composition_record_text`): only
    ``origin=measured`` is drawn as a measurement; an assumed, derived or
    inferred profile says so, and one without a record says that instead of
    passing for a measurement.
    """
    _, base, t = _core_profiles_slice(ods, options, _has_stored_zeff)
    stored = _stored_zeff(ods, base)
    if stored is None:
        raise ValueError(f"{base} carries no zeff on a grid.rho_tor_norm of the same length")
    rho, zeff, origin, record = stored
    label, style = _ZEFF_ORIGIN_LABELS[origin]
    method = _record_field(record, "method")
    finite = np.isfinite(zeff)
    if not finite.any():
        raise ValueError(f"{base}.zeff holds no finite value")
    series = Series(x=rho, y=zeff, label=f"Z_eff ({label})", style=style,
                    valid_mask=None if finite.all() else finite)
    return Profile1D(
        series=(series,),
        coordinate_label="rho_tor_norm",
        y_label="Z_eff",
        y_unit="",
        title=f"Z_eff stored in core_profiles, {_slice_title_time(t)}: {label}"
              + (f" ({method})" if method else ""),
        metadata={"origin": origin or "", "record": "" if record is None else str(record), "time": t},
    )


def _impurity_weights(options: Mapping[str, Any]) -> tuple[dict[str, float], float, str]:
    """``(elemental weights, target Z_eff, label)`` of the ``impurity_model=`` option.

    ``"vest"`` (the default) is the ``vest.yaml`` impurity-model preset, an
    assumption with its own status; a mapping ``{element: relative density}``
    is the caller's composition.  ``target_zeff=`` overrides either target.
    """
    model = options.get("impurity_model", "vest")
    if model is None or (isinstance(model, str) and model.lower() == "vest"):
        from vaft.machine_mapping.core_profiles import vest_impurity_model

        preset = vest_impurity_model(None)
        if preset is None:
            raise ValueError("vest.yaml holds no impurity_model preset; pass impurity_model={element: weight}")
        weights = {str(s["element"]): float(s["relative_density"]) for s in preset["species"]}
        target, source = float(preset["target_zeff"]), f"VEST preset, {preset.get('status', 'assumed')}"
    elif isinstance(model, Mapping) and model:
        weights = {str(element): float(weight) for element, weight in model.items()}
        target, source = 2.0, "caller"
    else:
        raise ValueError(f"impurity_model must be 'vest' or a non-empty {{element: weight}} mapping; got {model!r}")
    if options.get("target_zeff") is not None:
        target = float(options["target_zeff"])
    if any(not np.isfinite(w) or w < 0.0 for w in weights.values()) or not any(weights.values()):
        raise ValueError(f"impurity_model weights must be non-negative and not all zero; got {weights!r}")
    smallest = min(w for w in weights.values() if w > 0.0)
    ratio = ":".join(f"{w / smallest:.3g}" for w in weights.values())
    return weights, target, f"{':'.join(weights)} = {ratio} ({source})"


def _volume_weights_at(ods: Any, t: float, rho: np.ndarray) -> np.ndarray | None:
    """``dV`` per rho point from the equilibrium V(rho_tor_norm) of the same time, or ``None``.

    The slice is matched BY TIME within :data:`_IMPURITY_SLICE_TOLERANCE`; the
    weighting is :func:`vaft.process.profile.equilibrium_volume_weights`,
    which declines a constant V and a proxy radius it cannot re-derive -- the
    caller then says the stand-in is used.
    """
    if not np.isfinite(t) or not _count(ods, "equilibrium.time_slice"):
        return None
    times = slice_times(ods, "equilibrium.time_slice")
    if not np.isfinite(times).any():
        return None
    index = int(np.nanargmin(np.abs(times - t)))
    if abs(times[index] - t) > _IMPURITY_SLICE_TOLERANCE:
        return None
    from vaft.process.profile import equilibrium_volume_weights

    return equilibrium_volume_weights(ods, index, rho)


def _plasma_age(ods: Any, t: float, options: Mapping[str, Any]) -> tuple[float | None, str]:
    """``(age, how it was found)``: ``plasma_age_s=``, else the slice time minus the plasma onset.

    The onset is :func:`vaft.omas.plasma_timing.plasma_timing`'s, read from the
    diagnostics the ODS carries; an age that is unknown or not positive is
    ``None`` with the reason, and the coronal check is then not drawn.
    """
    if options.get("plasma_age_s") is not None:
        age = float(options["plasma_age_s"])
        if not np.isfinite(age) or age <= 0.0:
            raise ValueError(f"plasma_age_s must be a positive number of seconds; got {options['plasma_age_s']!r}")
        return age, "given"
    if not _count(ods, "magnetics.ip"):
        return None, "no magnetics.ip to time the plasma by"
    from vaft.omas.plasma_timing import plasma_timing

    try:
        timing = plasma_timing(ods)
    except (KeyError, ValueError, IndexError, TypeError) as error:
        return None, f"plasma timing failed: {error}"
    if not timing.found or timing.onset is None:
        return None, "no plasma onset found"
    if not np.isfinite(t):
        return None, "the slice stores no time"
    age = float(t) - float(timing.onset)
    if age <= 0.0:
        return None, f"slice at or before the plasma onset ({timing.onset * 1e3:.2f} ms)"
    return age, f"onset {timing.onset * 1e3:.2f} ms from {timing.source}"


def _impurity_inputs(ods: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """Everything the composition views resolve from the slice and the options, once."""
    _, base, t = _core_profiles_slice(ods, options, _has_kinetic_profiles)
    rho, te, ne = _kinetic_profiles(ods, base)
    missing = [name for name, value in (("grid.rho_tor_norm", rho), ("electrons.temperature", te),
                                        ("electrons.density_thermal (or density)", ne)) if value is None]
    if missing:
        raise ValueError(f"{base} has no {', '.join(missing)}")
    if not rho.shape == te.shape == ne.shape:
        raise ValueError(f"{base}: rho, T_e and n_e differ in length ({rho.size}, {te.size}, {ne.size})")
    ionization = options.get("ionization") or "coronal"
    if ionization not in IMPURITY_IONIZATIONS:
        raise ValueError(f"ionization must be one of {IMPURITY_IONIZATIONS}; got {ionization!r}")
    age, age_source = _plasma_age(ods, t, options)
    if ionization == "transient" and age is None:
        raise ValueError(f"ionization='transient' needs the plasma age: pass plasma_age_s= ({age_source})")
    weights, target, composition = _impurity_weights(options)
    return {
        "base": base, "time": t, "rho": rho, "te": te, "ne": ne,
        "weights": weights, "target": target, "composition": composition,
        "ionization": ionization, "age": age, "age_source": age_source,
        "volume_weights": _volume_weights_at(ods, t, rho),
        "tables": options.get("adf11_tables"), "cache_dir": options.get("adf11_cache_dir"),
    }


def _radial_composition(inputs: Mapping[str, Any], normalization: str) -> Any:
    from vaft.process.impurity import resolve_radial_composition

    return resolve_radial_composition(
        inputs["te"], inputs["ne"], inputs["rho"], inputs["weights"],
        normalization=normalization, target_zeff=inputs["target"],
        ionization=inputs["ionization"], plasma_age_s=inputs["age"],
        volume_weights=inputs["volume_weights"], tables=inputs["tables"],
        cache_dir=inputs["cache_dir"], time=inputs["time"],
    )


def _kinetic_profiles(ods: Any, base: str) -> tuple[Any, Any, Any]:
    """``(rho, T_e, n_e)`` of one slice, n_e in either spelling; ``None`` for what is absent."""
    ne = _array(ods, f"{base}.electrons.density_thermal")
    if ne is None:
        ne = _array(ods, f"{base}.electrons.density")
    return _array(ods, f"{base}.grid.rho_tor_norm"), _array(ods, f"{base}.electrons.temperature"), ne


def _has_kinetic_profiles(ods: Any, base: str) -> bool:
    rho, te, ne = _kinetic_profiles(ods, base)
    return rho is not None and te is not None and ne is not None and rho.shape == te.shape == ne.shape


def _impurity_available(ods: Any) -> str | None:
    """Why no slice holds rho, T_e and n_e (either spelling) of one length, or ``None``."""
    for index in range(_count(ods, "core_profiles.profiles_1d")):
        if _has_kinetic_profiles(ods, f"core_profiles.profiles_1d.{index}"):
            return None
    return ("core_profiles.profiles_1d.{i}.electrons.temperature and electrons.density_thermal "
            "(or density) on a grid.rho_tor_norm of the same length")


def _age_text(inputs: Mapping[str, Any]) -> str:
    if inputs["age"] is None:
        return f"no plasma age ({inputs['age_source']}): coronal check not drawn"
    return f"plasma age {inputs['age'] * 1e3:.1f} ms ({inputs['age_source']})"


#: At most this many markers per curve flag the points that are not coronal:
#: a Thomson-fitted grid has ~100 points, and a cross on each buries the curve.
_NOT_CORONAL_MARKERS = 25


def _not_coronal(rho: np.ndarray, y: np.ndarray, result: Any, label: str) -> list[Series]:
    """Markers on the points whose plasma is too young for the coronal charge states.

    Every such point is flagged, thinned evenly to :data:`_NOT_CORONAL_MARKERS`
    so the curve stays readable; the first and last of each run are kept so
    the flagged span is not shortened.
    """
    if result.coronal_valid is None:
        return []
    bad = ~np.asarray(result.coronal_valid, dtype=bool) & np.isfinite(y)
    if not bad.any():
        return []
    where = np.flatnonzero(bad)
    stride = max(1, int(np.ceil(where.size / _NOT_CORONAL_MARKERS)))
    edges = where[np.r_[True, np.diff(where) > 1] | np.r_[np.diff(where) > 1, True]]
    keep = np.union1d(where[::stride], edges)
    return [Series(x=rho[keep], y=y[keep], label=label,
                   style={"marker": "x", "markersize": 4, "linestyle": "none", "color": "emphasis:alert"})]


def _build_impurity_composition(ods: Any, **options: Any) -> Panels:
    """Radial Z_eff, charge moments, reduced impurity and dilution from the slice's own T_e, n_e.

    The elemental composition (``impurity_model=``, the VEST preset by
    default) is distributed over charge states by
    :func:`vaft.process.impurity.resolve_radial_composition` -- coronal, or
    transient at the plasma age -- and scaled by each normalization in
    ``normalizations=``; the first drives the moment, Z_I,eff and dilution
    panels.  Points where the plasma is younger than the coronal relaxation
    time are marked; a Z_eff the slice already stores is overlaid under the
    origin its record states.
    """
    inputs = _impurity_inputs(ods, options)
    asked = options.get("normalizations") or ("ne_weighted_mean", "fixed")
    asked = (asked,) if isinstance(asked, str) else tuple(dict.fromkeys(asked))
    unknown = [name for name in asked if name not in IMPURITY_NORMALIZATIONS]
    if unknown:
        raise ValueError(f"normalizations must be drawn from {IMPURITY_NORMALIZATIONS}; got {unknown!r}")
    primary = _radial_composition(inputs, asked[0])
    others = []
    for name in asked[1:]:
        try:
            others.append((name, _radial_composition(inputs, name)))
        except ValueError as error:
            warnings.warn(f"normalization {name!r} not drawn: {error}", UserWarning, stacklevel=2)
    rho, ionization = inputs["rho"], inputs["ionization"]
    target = inputs["target"]

    weighting = ("equilibrium dV" if inputs["volume_weights"] is not None
                 else "rho drho stand-in, no equilibrium V at this time")

    def rule(name: str, result: Any) -> str:
        """What the normalization closed, stated as the resolver closed it."""
        if name == "ne_weighted_mean":
            return f"<Z_eff>_ne = {target:g} ({weighting})"
        if name == "axis":
            return f"Z_eff(rho={result.normalization.get('at_rho', float('nan')):.2f}) = {target:g}"
        return f"fully stripped at Z_eff = {target:g}"

    zeff_traces = [Series(x=rho, y=primary.zeff, label=rule(asked[0], primary),
                          style={"color": palette(0), "lw": 1.8})]
    for k, (name, result) in enumerate(others, start=1):
        zeff_traces.append(Series(x=rho, y=result.zeff, label=rule(name, result),
                                  style={"color": palette(k), "linestyle": "--"}))
    stored = _stored_zeff(ods, inputs["base"])
    if stored is not None:
        label, style = _ZEFF_ORIGIN_LABELS[stored[2]]
        zeff_traces.append(Series(x=stored[0], y=stored[1], label=f"stored ({label})",
                                  style={**style, "linestyle": ":"}))
    young = "" if inputs["age"] is None else f"not coronal at {inputs['age'] * 1e3:.3g} ms"
    zeff_traces += _not_coronal(rho, primary.zeff, primary, young)
    zeff_panel = Profile1D(series=tuple(zeff_traces), coordinate_label="rho_tor_norm",
                           y_label="Z_eff", y_unit="",
                           title=f"{ionization} charge states; {rule(asked[0], primary).split(' (')[0]}: "
                                 f"n_s/n_e = {primary.scale:.3g} w_s")

    moments: list[Series] = []
    for k, element in enumerate(primary.elements):
        colour = palette(k)
        z_n = primary.charge_state_fractions[k].shape[-1] - 1
        moments.append(Series(x=rho, y=primary.mean_charge[:, k], label=f"<Z>_{element}",
                              style={"color": colour, "lw": 1.8}))
        if ionization == "transient":
            moments.append(Series(x=rho, y=primary.coronal_mean_charge[:, k],
                                  label=f"<Z>_{element} coronal", style={"color": colour, "linestyle": "--"}))
        moments.append(Series(x=rho, y=np.full(rho.size, float(z_n)), label=f"{element}{z_n}+ fully stripped",
                              style={"color": colour, "linestyle": ":", "lw": 1.0}))
        moments += _not_coronal(rho, primary.mean_charge[:, k], primary, young if k == 0 else "")
    moment_panel = Profile1D(series=tuple(moments), coordinate_label="rho_tor_norm",
                             y_label="<Z>", y_unit="", title=_age_text(inputs))

    reduced = Profile1D(
        series=(Series(x=rho, y=primary.effective_charge, label="Z_I,eff = S2/S1",
                       style={"color": palette(0)}),),
        coordinate_label="rho_tor_norm", y_label="Z_I,eff", y_unit="",
    )
    fractions = [Series(x=rho, y=primary.dilution_fraction, label="dilution 1 - n_H/n_e",
                        style={"color": "emphasis:strong", "lw": 1.8})]
    for k, element in enumerate(primary.elements):
        fractions.append(Series(x=rho, y=primary.elemental_fractions[:, k], label=f"n_{element}/n_e",
                                style={"color": palette(k), "linestyle": ("-", "--", ":", "-.")[k % 4]}))
    fraction_panel = Profile1D(series=tuple(fractions), coordinate_label="rho_tor_norm",
                               y_label="n / n_e", y_unit="")
    return Panels(
        models=(zeff_panel, moment_panel, reduced, fraction_panel), ncols=1, share_x=True,
        # One line: the renderer anchors a suptitle above the top axes and a
        # second line would grow off the canvas; the details sit in the
        # panel titles, which the layout makes room for.
        suptitle=(f"Impurity composition (model): {inputs['composition']}, "
                  f"{_slice_title_time(inputs['time'])}"),
    )


def _build_impurity_charge_states(ods: Any, **options: Any) -> Panels:
    """Charge-state fractions f_q(rho) of each element, one panel per element.

    The distribution depends on T_e, n_e and -- for ``ionization="transient"``
    -- the plasma age only, not on how much of each element there is, so it is
    taken from :func:`vaft.process.impurity.charge_state_moments` per element
    and no normalization (or its target) can make it fail.
    """
    from vaft.process.impurity import charge_state_moments

    inputs = _impurity_inputs(ods, options)
    rho, te, ne = inputs["rho"], inputs["te"], inputs["ne"]
    # The atomic data refuse a non-positive or non-finite T_e or n_e (a fitted
    # edge often reaches zero); those points are left undefined, as the
    # composition resolver leaves them.
    valid = np.isfinite(te) & np.isfinite(ne) & (te > 0.0) & (ne > 0.0)
    if not valid.any():
        raise ValueError(f"{inputs['base']} has no point with positive, finite T_e and n_e")
    panels = []
    for k, element in enumerate(inputs["weights"]):
        solved = np.asarray(charge_state_moments(
            element, te[valid], ne[valid], ionization=inputs["ionization"], age_s=inputs["age"],
            tables=inputs["tables"], cache_dir=inputs["cache_dir"])["fractions"], dtype=float)
        fractions = np.full((rho.size, solved.shape[-1]), np.nan)
        fractions[valid] = solved
        traces = tuple(
            Series(x=rho, y=fractions[:, q], label=f"{element}{q}+" if q else f"{element}0",
                   style={"color": palette(q)})
            for q in range(fractions.shape[-1])
        )
        panels.append(Profile1D(series=traces, coordinate_label="rho_tor_norm",
                                y_label="f_q", y_unit="",
                                title=f"{element}, {inputs['ionization']}"
                                      + ("" if k else f"; {_age_text(inputs)}")))
    return Panels(
        models=tuple(panels), ncols=1, share_x=True, share_y=True,
        suptitle=f"Charge-state fractions (model from T_e, n_e), {_slice_title_time(inputs['time'])}",
    )


RECIPES["core_profiles_profile_zeff"] = CallableRecipe(
    builder=_build_zeff_profile,
    description="Stored core_profiles Z_eff(rho), labelled by the origin its zeff_fit record states (#1565).",
    available=_zeff_profile_available,
    reads=_ZEFF_PROFILE_READS,
    backend=NEUTRAL,
)
RECIPES["impurity_profile_composition"] = CallableRecipe(
    builder=_build_impurity_composition,
    description="Radial Z_eff, <Z>, Z_I,eff and dilution from T_e, n_e through ADF11 charge states (#1565 Sec. 8).",
    available=_impurity_available,
    reads=_IMPURITY_COMPOSITION_READS,
    backend=NEUTRAL,
)
RECIPES["impurity_profile_charge_state_fraction"] = CallableRecipe(
    builder=_build_impurity_charge_states,
    description="Charge-state fractions f_q(rho) of each impurity element from T_e, n_e (#1565 Sec. 8).",
    available=_impurity_available,
    reads=_IMPURITY_COMPOSITION_READS,
    backend=NEUTRAL,
)


# ---------------------------------------------------------------------------
# Romero's voltage and volt-second balance
#
# compute_romero_flux_balance_ods evaluates every term; this view draws them.
# The plasma resistance is an upstream estimate with its own provenance,
# so none is assumed: without plasma_resistance= the view draws the
# terms that do not depend on it and the resistive part the balance
# *implies*, V_B - V_I, labelled as such and never as an independent V_R.
# ---------------------------------------------------------------------------


def _romero_resistance(value: Any, n: int) -> np.ndarray | None:
    """``plasma_resistance=`` as one value per slice [Ohm], or ``None`` when not given."""
    if value is None:
        return None
    if isinstance(value, (bool, str)) or (isinstance(value, np.ndarray) and value.dtype.kind in "bUS"):
        raise ValueError(f"plasma_resistance must be a number (or one per selected slice) in ohm; got {value!r}")
    try:
        r_p = np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()
    except (TypeError, ValueError):
        raise ValueError(
            f"plasma_resistance must be one value or one per selected slice ({n}) in ohm; got {value!r}"
        ) from None
    if not np.all(np.isfinite(r_p)) or np.any(r_p < 0.0):
        raise ValueError("plasma_resistance must be finite and non-negative")
    return r_p


def _build_romero_balance(ods: Any, **options: Any) -> Panels:
    """Romero's voltages, volt-seconds, internal inductance and closing resistance.

    ``V_B``, ``V_C``, ``V_I``, ``L_i``, ``Phi_B``, ``Phi_B_direct`` and
    ``Phi_I`` do not depend on the plasma resistance and are always drawn.
    With ``plasma_resistance=`` the view adds ``V_R = R_p (I_p - I_ni)``, the
    balance residual, ``Phi_R`` and ``Phi_closure``; without it, the
    resistive voltage and volt-seconds the balance implies (``V_B - V_I``,
    ``Phi_B - Phi_I``), which close it by construction.
    """
    from vaft.omas.process_wrapper import compute_romero_flux_balance_ods
    from vaft.omas.resistive_zeff import current_carrying_window

    asked = _range_option(options, "time_range")
    window = asked
    try:
        if window is None:
            window = current_carrying_window(ods)
        raw_ni = options.get("non_inductive_current")
        try:
            if isinstance(raw_ni, (bool, str)):
                raise TypeError
            i_ni = 0.0 if raw_ni is None else float(raw_ni)
        except (TypeError, ValueError):
            raise ValueError(f"non_inductive_current must be a number in ampere; got {raw_ni!r}") from None
        if not np.isfinite(i_ni):
            raise ValueError(f"non_inductive_current must be finite; got {raw_ni!r}")
        # R_p only enters V_R and what is built from it; those are taken from
        # a second call with the caller's R_p, never from this zero.
        out = compute_romero_flux_balance_ods(ods, R_p=0.0, I_ni=i_ni, time_range=window)
    except (KeyError, IndexError) as exc:
        raise ValueError(f"Romero's balance needs a multi-slice equilibrium: {exc}") from exc
    t = np.asarray(out["time"], dtype=float)
    if i_ni != 0.0:
        # I_ni is signed like the stored I_p; a magnitude passed on a
        # negative-current shot would enlarge |I_p - I_ni| instead of reducing it.
        ip = np.asarray([_get(ods, f"equilibrium.time_slice.{int(i)}.global_quantities.ip")
                         for i in out["time_index"]], dtype=float)
        # The orientation check is the np.sign comparison; the magnitude is a
        # bound on I_ni only and never replaces the signed I_p.
        ip_magnitude = np.abs(ip)
        if np.any(np.sign(ip) != np.sign(i_ni)) or abs(i_ni) >= ip_magnitude.min():
            raise ValueError(
                f"non_inductive_current={i_ni:g} A must carry the sign of I_p and stay below |I_p| "
                f"in the window ({ip_magnitude.min():.4g}-{ip_magnitude.max():.4g} A, sign {np.sign(ip[0]):+g})"
            )
    r_p = _romero_resistance(options.get("plasma_resistance"), t.size)
    given = None
    if r_p is not None:
        given = compute_romero_flux_balance_ods(ods, R_p=r_p, I_ni=i_ni, time_range=window)

    voltages = [
        Series(x=t, y=out["V_B"], label="V_B = -dpsi_B/dt (boundary)", style={"color": palette(0), "lw": 1.8}),
        Series(x=t, y=out["V_I"], label="V_I (internal inductive)", style={"color": palette(1)}),
        Series(x=t, y=out["V_C"], label="V_C = -d(psi_B + L_i I_p)/dt", style={"color": palette(2), "linestyle": "--"}),
    ]
    flux = [
        Series(x=t, y=out["Phi_B"], label="Phi_B = int V_B dt", style={"color": palette(0), "lw": 1.8}),
        Series(x=t, y=out["Phi_B_direct"], label="-(psi_B - psi_B(t0)) direct",
               style={"color": palette(0), "linestyle": "none", "marker": "o", "markersize": 4}),
        Series(x=t, y=out["Phi_I"], label="Phi_I", style={"color": palette(1)}),
    ]
    if given is None:
        voltages.append(Series(x=t, y=out["V_B"] - out["V_I"], label="V_B - V_I (implied resistive)",
                               style={"color": palette(3), "linestyle": ":"}))
        flux.append(Series(x=t, y=out["Phi_B"] - out["Phi_I"], label="Phi_B - Phi_I (implied resistive)",
                           style={"color": palette(3), "linestyle": ":"}))
    else:
        voltages += [
            Series(x=t, y=given["V_R"], label="V_R = R_p (I_p - I_ni)", style={"color": palette(3)}),
            Series(x=t, y=given["balance_residual"], label="residual V_B - V_R - V_I",
                   style={"color": "emphasis:alert", "linestyle": ":"}),
        ]
        flux += [
            Series(x=t, y=given["Phi_R"], label="Phi_R", style={"color": palette(3)}),
            Series(x=t, y=given["Phi_closure"], label="closure Phi_B - Phi_R - Phi_I",
                   style={"color": "emphasis:alert", "linestyle": ":"}),
        ]
    micro = 1e6
    resistance = [Series(x=t, y=out["R_closing"] * micro, label="R_closing = (V_B - V_I)/(I_p - I_ni)",
                         style={"color": palette(3), "marker": "o", "linestyle": "none"})]
    if r_p is not None:
        resistance.append(Series(x=t, y=r_p * micro, label="R_p given", style={"color": "role:reference"}))
    assumption = ("I_ni = 0 (purely Ohmic, assumed)" if raw_ni is None
                  else f"I_ni = {i_ni:g} A (given)")
    # A caller's window is the axis, as on every windowed time history; the
    # default (current-carrying) window is just where the slices are.
    limits = None if asked is None else (float(asked[0]), float(asked[1]))
    panels = Panels(
        models=(
            LineSeries(series=tuple(voltages), x_label="Time", x_unit="s", y_label="Voltage", y_unit="V",
                       title="no R_p given: the resistive part is implied, not measured" if r_p is None
                       else "R_p given by the caller"),
            LineSeries(series=tuple(flux), x_label="Time", x_unit="s", y_label="Volt-seconds", y_unit="Wb"),
            LineSeries(series=(Series(x=t, y=out["L_i"] * micro, label="L_i = mu0 R0 li_3 / 2",
                                      style={"color": palette(0)}),),
                       x_label="Time", x_unit="s", y_label="L_i", y_unit="uH",
                       title=f"R0 = {out['R0']:.3f} m"),
            LineSeries(series=tuple(resistance), x_label="Time", x_unit="s", y_label="Plasma resistance",
                       y_unit="uOhm"),
        ),
        ncols=1, share_x=True,
        suptitle=f"Romero voltage and volt-second balance, {assumption}",
    )
    if limits is None:
        return panels
    return replace(panels, models=tuple(replace(panel, x_limits=limits) for panel in panels.models))


RECIPES["summary_time_romero_balance"] = CallableRecipe(
    builder=_build_romero_balance,
    description="Romero's boundary, inductive and resistive voltages and volt-seconds (#781, #1590).",
    reads=(*_EQUILIBRIUM_SLICE_READS,
           "equilibrium.time_slice.{i}.global_quantities.li_3",
           "tf.r0", *_WALL_LIMITER_READS, *_RESISTIVE_ZEFF_COPY_READS),
    backend=OMAS_BOUND,
    reason="vaft.omas.process_wrapper.compute_romero_flux_balance_ods subscripts the ODS and derives li_3 on a copy",
    windowed=True,
)



# ---------------------------------------------------------------------------
# camera_visible: raster frames and their pinhole-projected EFIT/field-line
# overlays. This needs real computation (frame resolution, projection), not a
# path read, so it uses CallableRecipe -- the extraction logic itself lives in
# vaft.omas.process_wrapper (already covered by its own tests); these builders
# only repackage its dict outputs into Image2D/GeometryLayer view models.
# ---------------------------------------------------------------------------


def _camera_visible_frame_prefix(channel: int, detector: int) -> str:
    return f"camera_visible.channel.{channel}.detector.{detector}.frame"


def _camera_visible_channel_name(ods: Any, channel: int) -> str:
    return str(
        _get(ods, f"camera_visible.channel.{channel}.name", f"Camera Ch {channel}")
    )


def _resolve_camera_visible_frame(
    ods: Any, *, channel: int, detector: int, options: Mapping[str, Any]
):
    from vaft.omas.process_wrapper import _resolve_camera_frame

    return _resolve_camera_frame(
        ods,
        channel=channel,
        detector=detector,
        frame_index=options.get("frame_index"),
        frame_time=options.get("time"),
    )


def _camera_visible_frame_image(
    ods: Any, *, channel: int, detector: int, frame_index: int
) -> np.ndarray:
    path = f"{_camera_visible_frame_prefix(channel, detector)}.{frame_index}.image_raw"
    image = _array(ods, path)
    if image is None:
        raise ValueError(f"{path} is not available")
    return image


def _efit_overlay_layers(
    overlay: Mapping[str, Any], *, options: Mapping[str, Any]
) -> list[GeometryLayer]:
    layers: list[GeometryLayer] = []
    if options.get("show_wall", True) and overlay["wall_uv"].size:
        layers.append(
            GeometryLayer(
                r=overlay["wall_uv"][:, 0],
                z=overlay["wall_uv"][:, 1],
                kind="points",
                label="Wall",
                # Camera overlays keep literal colours: they must contrast with a
                # photograph, not follow a theme.
                style={"marker": "o", "markersize": 1, "color": "yellow"},
            )
        )
    if options.get("show_lcfs", True) and overlay["lcfs_uv"].size:
        layers.append(
            GeometryLayer(
                r=overlay["lcfs_uv"][:, 0],
                z=overlay["lcfs_uv"][:, 1],
                kind="points",
                label="LCFS",
                style={"marker": "o", "markersize": 1.5, "color": "magenta"},
            )
        )
    if options.get("show_magnetic_axis", True) and overlay["magnetic_axis_uv"].size:
        layers.append(
            GeometryLayer(
                r=overlay["magnetic_axis_uv"][:, 0],
                z=overlay["magnetic_axis_uv"][:, 1],
                kind="points",
                label="Magnetic axis",
                style={"marker": "+", "markersize": 8, "color": "cyan"},
            )
        )
    flux_surfaces_uv = overlay.get("flux_surfaces_uv") or {}
    for index, level in enumerate(sorted(flux_surfaces_uv)):
        points = flux_surfaces_uv[level]
        if points.size == 0:
            continue
        layers.append(
            GeometryLayer(
                r=points[:, 0],
                z=points[:, 1],
                kind="points",
                label="psi surfaces" if index == 0 else "",
                style={"marker": "o", "markersize": 1, "color": "tab:cyan"},
            )
        )
    return layers


#: What may be drawn over a camera frame, and the projection methods that map
#: machine geometry into its pixels.
from vaft.plot.machine_geometry import MACHINE_GEOMETRY_FAMILIES

CAMERA_OVERLAYS = ("wall", "equilibrium", "field_line", "vacuum_field_line", "machine_geometry", "equilibrium_section") + MACHINE_GEOMETRY_FAMILIES

#: Where a vacuum field line is seeded when ``seeds=`` names none [m]: VEST's
#: startup reference point, the one ``startup_proxies_time`` reads.
DEFAULT_VACUUM_FIELD_LINE_SEEDS = ((0.4, 0.0),)
CAMERA_PROJECTIONS = ("calibrated",)


def _overlay_option(
    options: Mapping[str, Any], vocabulary: Sequence[str] = CAMERA_OVERLAYS
) -> tuple[str, ...]:
    """Normalise ``overlay=``: a name, a sequence of names, or nothing.

    ``vocabulary`` is the plot's own overlay set -- the camera's
    (:data:`CAMERA_OVERLAYS`) or the poloidal one
    (:data:`POLOIDAL_OVERLAYS`).
    """
    overlay = options.get("overlay", ())
    if overlay is None or overlay == "" or overlay is False:
        return ()
    if isinstance(overlay, str):
        names = (overlay,)
    elif isinstance(overlay, (list, tuple, set, frozenset)) and all(isinstance(n, str) for n in overlay):
        names = tuple(overlay)
    else:
        raise ValueError(
            f"overlay must be a name or a sequence of names from {', '.join(vocabulary)}; "
            f"got {overlay!r}"
        )
    unknown = [name for name in names if name not in vocabulary]
    if unknown:
        raise ValueError(
            f"unknown overlay {unknown[0]!r}; overlays are {', '.join(vocabulary)}"
        )
    return tuple(dict.fromkeys(names))


def _projection_option(options: Mapping[str, Any], shot: Any):
    """Resolve ``projection=``: a method name or a ``CameraProjection``."""
    from vaft.omas.process_wrapper import camera_projection_for
    from vaft.process.camera_geometry import CameraProjection

    projection = options.get("projection", "calibrated")
    if isinstance(projection, CameraProjection):
        return projection
    if projection not in CAMERA_PROJECTIONS:
        raise ValueError(
            f"projection must be one of {', '.join(CAMERA_PROJECTIONS)} or a "
            f"CameraProjection; got {projection!r}"
        )
    try:
        return camera_projection_for(
            int(shot), pose_path=options.get("pose_path"), intrinsics_path=options.get("intrinsics_path")
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        raise ValueError(
            f"no calibrated camera projection is available for shot {shot!r}: {exc}"
        ) from exc


def _field_line_seed(options: Mapping[str, Any]) -> tuple[float, float, float]:
    """``(r0, z0, phi0)`` from ``field_line_start=`` or ``r0=``/``z0=``/``phi0=``."""
    start = options.get("field_line_start")
    if start is not None:
        values = tuple(float(v) for v in start)
        if len(values) not in (2, 3):
            raise ValueError("field_line_start must be (r0, z0) or (r0, z0, phi0) in metres and radians")
        return values[0], values[1], values[2] if len(values) == 3 else float(options.get("phi0", 0.0))
    if options.get("r0") is None or options.get("z0") is None:
        raise ValueError(
            "overlay='field_line' needs a seed: pass field_line_start=(r0, z0[, phi0]) "
            "or r0= and z0= in metres"
        )
    return float(options["r0"]), float(options["z0"]), float(options.get("phi0", 0.0))


def _build_camera_visible_image(ods: Any, **options: Any) -> Image2D:
    """One camera frame with optional overlays through one projection.

    ``overlay`` names what is drawn over the frame -- ``wall``, ``equilibrium``
    (LCFS, magnetic axis, flux surfaces) and ``field_line`` (a traced line
    from a seed) -- and ``projection`` how machine geometry becomes pixels:
    the calibrated model packaged for the shot, or a ``CameraProjection`` of
    the caller's own.  Field-line tracing stays in the process layer; this
    only projects and draws its result.
    """
    from vaft.process.camera_geometry import CameraProjection

    channel = int(options.get("channel", 0))
    detector = int(options.get("detector", 0))
    idx, resolved_time, _shape = _resolve_camera_visible_frame(
        ods, channel=channel, detector=detector, options=options
    )
    image = _camera_visible_frame_image(ods, channel=channel, detector=detector, frame_index=idx)
    channel_name = _camera_visible_channel_name(ods, channel)
    overlays = _overlay_option(options)
    if "equilibrium_section" in overlays and len(overlays) != 1:
        raise ValueError("equilibrium_section is a complete camera overlay; select it alone")
    layers: list[GeometryLayer] = []
    notes: list[str] = []
    section = None
    if overlays:
        from vaft.omas.process_wrapper import (
            compute_camera_visible_efit_overlay,
            compute_camera_visible_field_line_overlay,
        )

        shot = options.get("shot")
        if shot in (None, ""):
            shot = _get(ods, "dataset_description.data_entry.pulse")
        if shot in (None, "") and not isinstance(options.get("projection"), CameraProjection):
            raise ValueError(
                "an overlay needs the shot to look its camera pose up by: the ODS stores "
                "no dataset_description.data_entry.pulse; pass shot= or a CameraProjection"
            )
        projection = _projection_option(options, shot)
        if "equilibrium_section" in overlays:
            from vaft.plot.equilibrium_section import DEFAULT_SECTION_PHI, DEFAULT_FLUX_LEVELS, build_equilibrium_section

            pulse = _get(ods, "dataset_description.data_entry.pulse")
            if shot is None:
                raise ValueError("equilibrium_section requires the camera and equilibrium source shot")
            if pulse is not None and int(pulse) != int(shot):
                raise ValueError("equilibrium_section requires camera and equilibrium from the same shot")
            if projection.provenance.get("shot") not in (None, int(shot)):
                raise ValueError("camera projection shot differs from the source shot")
            section = build_equilibrium_section(
                ods, time=resolved_time,
                section_phi=float(options.get("section_phi", DEFAULT_SECTION_PHI)),
                flux_surface_levels=tuple(options.get("flux_surface_levels", DEFAULT_FLUX_LEVELS)),
                projection=projection,
            )
            layers.extend(section.camera_layers)
            notes.append(
                f"R-Z section phi={np.rad2deg(section.section_phi):.1f} deg; "
                f"equilibrium t={section.equilibrium_time * 1e3:.1f} ms; "
                f"delta t={(resolved_time - section.equilibrium_time) * 1e3:+.1f} ms"
            )
        selected_families = tuple(name for name in overlays if name in MACHINE_GEOMETRY_FAMILIES)
        if "machine_geometry" in overlays or selected_families:
            from vaft.plot.machine_geometry import machine_geometry_view

            geometry_data = options.get("geometry_data", ods)
            geometry_manifest = options.get("geometry_manifest")
            if geometry_data is not ods and geometry_manifest is None:
                raise ValueError("separate geometry_data requires geometry_manifest provenance")
            if geometry_manifest is not None and geometry_data is ods and geometry_manifest.get("kind") == "cross-shot-diagnostic-fixture":
                raise ValueError("cross-shot geometry_manifest requires geometry_data= for the fixture")
            family_option = options.get("geometry_families")
            families = (None if family_option is None else
                        (family_option,) if isinstance(family_option, str) else tuple(family_option))
            if "machine_geometry" not in overlays:
                if families is not None:
                    raise ValueError("geometry_families requires overlay='machine_geometry'; use overlay family names directly otherwise")
                families = selected_families
            geometry = machine_geometry_view(
                geometry_data, "camera", families=families,
                manifest=geometry_manifest, projection=projection,
                axis_length=float(options.get("axis_length", 0.25)),
            )
            layers.extend(geometry.layers)
            notes.append("machine geometry")
        if "wall" in overlays or "equilibrium" in overlays:
            sweep = options.get("theta_deg_range")
            geometry = compute_camera_visible_efit_overlay(
                ods, int(shot), channel=channel, detector=detector, frame_index=idx,
                flux_surface_levels=tuple(options.get("flux_surface_levels", (0.25, 0.5, 0.75, 0.95)))
                if "equilibrium" in overlays else (),
                projection=projection,
                # Every layer is swept toroidally, so the sweep width decides
                # whether nested flux surfaces read as contours or fill in as a
                # sheet.  The default spans the camera's view; a narrow range
                # shows the surfaces themselves.
                **({} if sweep is None else {"theta_deg_range": tuple(sweep)}),
            )
            # An explicit show_* flag refines within the overlay it belongs to.
            layer_options = {
                "show_wall": options.get("show_wall", "wall" in overlays) and "wall" in overlays,
                "show_lcfs": options.get("show_lcfs", True) and "equilibrium" in overlays,
                "show_magnetic_axis": options.get("show_magnetic_axis", True) and "equilibrium" in overlays,
            }
            layers.extend(_efit_overlay_layers(geometry, options=layer_options))
            notes.append(" + ".join(name for name in ("wall", "equilibrium") if name in overlays))
        if "field_line" in overlays:
            r0, z0, phi0 = _field_line_seed(options)
            result = compute_camera_visible_field_line_overlay(
                ods, int(shot), r0=r0, z0=z0, phi0=phi0, channel=channel, detector=detector,
                frame_index=idx, dphi_deg=float(options.get("dphi_deg", 1.0)),
                max_length_m=float(options.get("max_length_m", 50.0)),
                direction=options.get("direction", "forward"),
                use_wall_boundary=options.get("use_wall_boundary", True),
                projection=projection,
            )
            layers.extend(_field_line_layers(result["field_line_uv"]))
            notes.append(f"field line R0={r0:.3f} m, Z0={z0:.3f} m, stop: {result['trace']['termination_reason']}")
        if "vacuum_field_line" in overlays:
            records = _vacuum_field_line_records(ods, options, shot=shot, time=resolved_time, projection=projection)
            for number, record in enumerate(records):
                uv = np.column_stack([
                    np.where(record["in_image"], record["u"], np.nan),
                    np.where(record["in_image"], record["v"], np.nan),
                ])
                layers.extend(_field_line_layers(
                    uv, label=f"vacuum field line R={record['seed'][0]:.3f} m, Z={record['seed'][1]:.3f} m",
                    vacuum=number,
                ))
            notes.append(
                f"vacuum field lines at t={records[0]['time'] * 1e3:.1f} ms from "
                + ", ".join(f"({r:.3f}, {z:.3f}) m" for r, z in (rec["seed"] for rec in records))
                if records else "no vacuum field line seeds"
            )
    default_title = (
        f"FAST camera shot {shot}: t={resolved_time * 1e3:.1f} ms\n"
        f"R-Z section phi={np.rad2deg(section.section_phi):.1f}°; "
        f"EFIT t={section.equilibrium_time * 1e3:.1f} ms "
        f"(Δt={(resolved_time - section.equilibrium_time) * 1e3:+.1f} ms)"
        if section is not None else
        f"{channel_name} frame {idx} @ t={resolved_time:.4f}s"
        + (f" -- shot {shot}: {'; '.join(notes)}" if notes else "")
    )
    title = options.get("title", default_title)
    geometry_manifest = options.get("geometry_manifest")
    if ("machine_geometry" in overlays or any(name in MACHINE_GEOMETRY_FAMILIES for name in overlays)) and geometry_manifest and geometry_manifest.get("kind") == "cross-shot-diagnostic-fixture":
        from vaft.plot.machine_geometry import cross_shot_notice
        title += "\n" + cross_shot_notice(geometry_manifest["geometry_reference"]["source_shot"])
    vmin, vmax, value_label = _camera_colour_scale(image, options, label="Digital levels")
    return Image2D(
        values=image, value_label=value_label, title=title, overlays=tuple(layers),
        vmin=vmin, vmax=vmax,
    )


def _explicit_colour_limits(options: Mapping[str, Any]) -> dict[str, Any]:
    """The caller's ``vmin``/``vmax``, refused unless finite numbers."""
    given = {name: options.get(name) for name in ("vmin", "vmax")}
    for name, value in given.items():
        if value is not None and not (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number; got {value!r}")
    return given


def _camera_range_note(given: Mapping[str, Any], *, symmetric: bool = False) -> str:
    """Name the source of each limit when at least one is automatic."""
    from vaft.plot.color_limits import (
        ROBUST_PERCENTILES,
        SYMMETRIC_PERCENTILE,
        robust_range_note,
        symmetric_range_note,
    )

    if given["vmin"] is None and given["vmax"] is None:
        return symmetric_range_note() if symmetric else robust_range_note()
    if symmetric:
        magnitude = f"p{SYMMETRIC_PERCENTILE:g} of |value|"
        low, high = f"-{magnitude}", f"+{magnitude}"
    else:
        low, high = (f"p{p:g}" for p in ROBUST_PERCENTILES)
    if given["vmin"] is not None:
        return f"vmin=caller, vmax={high}"
    return f"vmin={low}, vmax=caller"


def _camera_colour_scale(
    image: np.ndarray, options: Mapping[str, Any], *, label: str, symmetric: bool = False,
) -> tuple[float | None, float | None, str]:
    """``(vmin, vmax, colour-bar label)`` of a camera image (#2533).

    The default range comes from percentiles, not the raw extremes, so a few
    hot or saturated pixels do not set the colour bar; a signed image gets a
    range symmetric about zero, so a diverging map's centre colour is zero.
    An explicit ``vmin=``/``vmax=`` wins on its own side, and the label says
    when any side was clipped.
    """
    from vaft.plot.color_limits import robust_limits, symmetric_limits

    given = _explicit_colour_limits(options)
    if given["vmin"] is not None and given["vmax"] is not None:
        if not given["vmin"] < given["vmax"]:
            raise ValueError(f"vmin must be below vmax; got {given['vmin']!r}, {given['vmax']!r}")
        return float(given["vmin"]), float(given["vmax"]), label
    low, high = symmetric_limits(image) if symmetric else robust_limits(image)
    if low is None:
        return given["vmin"], given["vmax"], label
    vmin = low if given["vmin"] is None else float(given["vmin"])
    vmax = high if given["vmax"] is None else float(given["vmax"])
    if not vmin < vmax:
        raise ValueError(
            f"the explicit {'vmin' if given['vmin'] is not None else 'vmax'}={vmin if given['vmin'] is not None else vmax!r} "
            f"leaves no range against the default {'vmax' if given['vmin'] is not None else 'vmin'}; pass both"
        )
    note = _camera_range_note(given, symmetric=symmetric)
    # The signed one-sided note overflows the default colour bar on one line.
    separator = "\n" if symmetric and (given["vmin"] is not None or given["vmax"] is not None) else " "
    return vmin, vmax, f"{label}{separator}({note})"


def _field_line_layers(
    field_line_uv: np.ndarray, *, label: str = "Field line", vacuum: int | None = None
) -> list[GeometryLayer]:
    """The traced line and its end points, in pixel space.

    ``vacuum`` is the seed number of a vacuum field line: it is drawn in its
    own colour without end markers, and its pixels may hold ``nan`` where the
    trace leaves the image, which breaks the line rather than joining across.
    """
    layers: list[GeometryLayer] = []
    if vacuum is not None:
        colours = ("cyan", "orange", "lime", "magenta", "yellow")
        if np.isfinite(field_line_uv).all(axis=1).sum() >= 2:
            layers.append(GeometryLayer(
                r=field_line_uv[:, 0], z=field_line_uv[:, 1], kind="polyline", label=label,
                style={"color": colours[int(vacuum) % len(colours)], "linewidth": 1.2},
            ))
        return layers
    if field_line_uv.shape[0] >= 2:
        layers.append(GeometryLayer(
            r=field_line_uv[:, 0], z=field_line_uv[:, 1], kind="polyline", label=label,
            style={"color": "red", "linewidth": 1.5},
        ))
    if field_line_uv.shape[0] >= 1:
        layers.append(GeometryLayer(
            r=field_line_uv[:1, 0], z=field_line_uv[:1, 1], kind="points", label="Start",
            style={"marker": "o", "markersize": 8, "color": "lime"},
        ))
    if field_line_uv.shape[0] >= 2:
        layers.append(GeometryLayer(
            r=field_line_uv[-1:, 0], z=field_line_uv[-1:, 1], kind="points", label="End",
            style={"marker": "o", "markersize": 8, "color": "blue"},
        ))
    return layers


def _vacuum_field_line_seeds(ods: Any, options: Mapping[str, Any], time: float) -> list[tuple[float, float]]:
    """``seeds=``, or the default seed plus the ECR radius when ``ec_frequency_Hz=`` asks.

    An explicit ``seeds=`` is used as given.  Without one the line starts at
    :data:`DEFAULT_VACUUM_FIELD_LINE_SEEDS`; ``ec_frequency_Hz=`` adds a seed on
    the midplane at that source's resonance radius at ``time``.
    """
    seeds = options.get("seeds")
    if seeds is not None:
        try:
            parsed = [(float(seed[0]), float(seed[1])) for seed in seeds]
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"seeds must be a sequence of (R, Z) pairs in metres; got {seeds!r}") from None
        if not parsed:
            raise ValueError("seeds= names no (R, Z) seed")
        return parsed
    parsed = [tuple(seed) for seed in DEFAULT_VACUUM_FIELD_LINE_SEEDS]
    frequency = _ec_frequency_option(options, None)
    if frequency is not None:
        for layer in _ecr_layers(ods, time, frequency, np.array([0.0])):
            if layer.kind == "polyline":
                parsed.append((float(layer.r[0]), 0.0))
    return parsed


def _vacuum_field_line_records(ods: Any, options: Mapping[str, Any], *, shot: Any, time: float, projection: Any):
    """Vacuum field lines at the displayed frame's time, projected into its pixels.

    Traced through the coils' and vessel's vacuum field only
    (:func:`vaft.omas.compute_camera_visible_vacuum_field_lines`), never an
    equilibrium, on a private copy: the evaluator stores the vessel currents
    it solves.
    """
    from vaft.omas.process_wrapper import compute_camera_visible_vacuum_field_lines

    if not _has(ods, "tf.b_field_tor_vacuum_r.data"):
        raise ValueError(
            "overlay='vacuum_field_line' needs tf.b_field_tor_vacuum_r: a vacuum field "
            "line has no pitch without the toroidal field"
        )
    if not _has(ods, "pf_active.time"):
        raise ValueError(
            "overlay='vacuum_field_line' needs pf_active currents to evaluate the vacuum field"
        )
    seeds = _vacuum_field_line_seeds(ods, options, time)
    private = _isolated_copy(ods, _STARTUP_ROOTS)
    return compute_camera_visible_vacuum_field_lines(
        private, shot=int(shot), time=float(time), seeds=seeds, projection=projection,
        resolution=int(options.get("resolution", 65)),
        dphi_deg=float(options.get("dphi_deg", 1.0)),
        max_length_m=float(options.get("max_length_m", 30.0)),
        max_turns=None if options.get("max_turns") is None else float(options["max_turns"]),
    )


def _build_camera_visible_image_frame(ods: Any, **options: Any) -> Image2D:
    """Preset of the image API: the bare frame."""
    return _build_camera_visible_image(ods, **{**options, "overlay": ()})


def _preset_overlays(options: Mapping[str, Any], *, field_line: bool) -> tuple[str, ...]:
    """Overlay names the legacy ``show_*`` flags of a preset spell out."""
    names: list[str] = []
    if options.get("show_wall", not field_line):
        names.append("wall")
    if options.get("show_lcfs", not field_line) or options.get("show_magnetic_axis", not field_line) or (
        field_line and options.get("flux_surface_levels")
    ):
        names.append("equilibrium")
    if field_line:
        names.append("field_line")
    return tuple(names)


def _build_camera_visible_image_efit_overlay(ods: Any, **options: Any) -> Image2D:
    """Preset of the image API: the frame with wall and equilibrium overlays."""
    return _build_camera_visible_image(
        ods, **{**options, "overlay": _preset_overlays(options, field_line=False)}
    )


def _build_camera_visible_image_field_line(ods: Any, **options: Any) -> Image2D:
    """Preset of the image API: the frame with a traced field line (plus what ``show_*`` asks)."""
    return _build_camera_visible_image(
        ods, **{**options, "overlay": _preset_overlays(options, field_line=True)}
    )


def _build_camera_visible_image_vacuum_field_line(ods: Any, **options: Any) -> Image2D:
    """Preset of the image API: the frame with vacuum field lines (plus what ``show_*`` asks)."""
    # Nothing from an equilibrium unless a show_* flag asks: before breakdown
    # there is none, and the point of this preset is the field without one.
    names = ["wall"] if options.get("show_wall", False) else []
    if options.get("show_lcfs", False) or options.get("show_magnetic_axis", False):
        names.append("equilibrium")
    return _build_camera_visible_image(
        ods, **{**options, "overlay": (*names, "vacuum_field_line")}
    )


def _build_camera_visible_animation_frames(ods: Any, **options: Any) -> ImageSequence:
    channel = int(options.get("channel", 0))
    detector = int(options.get("detector", 0))
    prefix = _camera_visible_frame_prefix(channel, detector)
    n_frames = _count(ods, prefix)
    indices = options.get("frame_indices")
    if indices is None:
        indices = range(n_frames)

    frames = []
    times = []
    for index in indices:
        image = _array(ods, f"{prefix}.{index}.image_raw")
        if image is None:
            continue
        frames.append(image)
        times.append(float(_get(ods, f"{prefix}.{index}.time", 0.0)))
    if not frames:
        raise ValueError("No camera_visible frames available to animate.")

    # One scale over the sequence by the single-frame rule: the widest of
    # the frames' robust ranges, so no frame's hot pixels set it (#2533).
    # An explicit vmin=/vmax= wins on its own side.
    from vaft.plot.color_limits import robust_limits

    ranges = [r for r in (robust_limits(frame) for frame in frames) if r[0] is not None]
    explicit = _explicit_colour_limits(options)
    value_label = "Digital levels"
    vmin = vmax = None
    if ranges:
        vmin = min(low for low, _ in ranges)
        vmax = max(high for _, high in ranges)
        if explicit["vmin"] is None or explicit["vmax"] is None:
            value_label += f" ({_camera_range_note(explicit)}, widest frame)"
    if explicit["vmin"] is not None:
        vmin = float(explicit["vmin"])
    if explicit["vmax"] is not None:
        vmax = float(explicit["vmax"])
    if vmin is not None and vmax is not None and not vmin < vmax:
        raise ValueError(f"vmin must be below vmax; got {vmin!r}, {vmax!r}")
    return ImageSequence(
        frames=tuple(frames),
        time=np.asarray(times, dtype=float),
        value_label=value_label,
        vmin=vmin, vmax=vmax,
    )


# ---------------------------------------------------------------------------
# Camera fluctuation views
# ---------------------------------------------------------------------------


def _camera_visible_frame_times(ods: Any, *, channel: int, detector: int) -> np.ndarray:
    prefix = _camera_visible_frame_prefix(channel, detector)
    count = _count(ods, prefix)
    if not count:
        raise ValueError(f"{prefix} holds no frames")
    return np.asarray(
        [float(_get(ods, f"{prefix}.{i}.time", np.nan)) for i in range(count)], dtype=float
    )


def _camera_visible_frame_window(
    ods: Any, *, channel: int, detector: int, first: int, last: int
) -> np.ndarray:
    """Frames ``first..last`` inclusive, as one cube."""
    return np.stack(
        [
            _camera_visible_frame_image(ods, channel=channel, detector=detector, frame_index=i)
            for i in range(first, last + 1)
        ]
    )


def _camera_visible_region(options: Mapping[str, Any]):
    region = options.get("region")
    return None if region is None else tuple(int(v) for v in region)


def _build_camera_visible_image_fluctuation(ods: Any, **options: Any) -> Image2D:
    """One frame with its local temporal background removed.

    Only the frames the local mean needs are read, and the answer is the one
    subtracting over the whole record would give.  That takes a span of a full
    window either side of the target rather than half: with only half, the
    sub-cube's own edge would shrink the window again -- for the first frame of
    a 15-frame window, over four frames instead of eight -- and the frames at
    the ends of a record would come out wrong.
    """
    from vaft.process.camera_fluctuation import (
        BACKGROUND_FRAMES_50KFPS,
        subtract_temporal_background,
    )

    channel = int(options.get("channel", 0))
    detector = int(options.get("detector", 0))
    idx, resolved_time, _shape = _resolve_camera_visible_frame(
        ods, channel=channel, detector=detector, options=options
    )
    count = _count(ods, _camera_visible_frame_prefix(channel, detector))
    window = int(options.get("background_frames", BACKGROUND_FRAMES_50KFPS))
    first = max(0, idx - window)
    last = min(count - 1, idx + window)
    cube = _camera_visible_frame_window(
        ods, channel=channel, detector=detector, first=first, last=last
    )
    # Not clamped to the cube: the span above already holds every frame the
    # whole-record window would average, and clamping would substitute a
    # narrower window whenever the record is shorter than the one asked for.
    fluctuation = subtract_temporal_background(cube, window_frames=window)
    channel_name = _camera_visible_channel_name(ods, channel)
    # Two lines: one line is wider than a 1024-column frame's axes (#2533).
    title = options.get(
        "title",
        f"{channel_name} frame {idx} @ t={resolved_time:.4f}s\n"
        f"{window}-frame background removed",
    )
    values = fluctuation[idx - first]
    vmin, vmax, value_label = _camera_colour_scale(
        values, options, label="Digital levels, background removed", symmetric=True,
    )
    return Image2D(
        values=values,
        value_label=value_label,
        title=title,
        cmap=options.get("cmap", "RdBu_r"),
        vmin=vmin, vmax=vmax,
    )


def _camera_visible_region_signal(ods: Any, **options: Any):
    """``(time, signal)`` of the summed region, with its temporal background removed.

    Summation and the local-mean subtraction are both linear, so summing the
    region first and detrending the resulting series is identical to detrending
    every pixel and then summing -- and never materialises the cube.
    """
    from vaft.process.camera_fluctuation import (
        BACKGROUND_FRAMES_50KFPS,
        subtract_temporal_background,
        summed_region_signal,
    )

    channel = int(options.get("channel", 0))
    detector = int(options.get("detector", 0))
    times = _camera_visible_frame_times(ods, channel=channel, detector=detector)
    window = options.get("time_range")
    keep = slice(None)
    if window is not None:
        inside = np.nonzero((times >= float(window[0])) & (times <= float(window[1])))[0]
        if inside.size < 2:
            raise ValueError(
                f"time_range {tuple(window)} holds {inside.size} camera frame(s); "
                f"the record spans {times[0]:.4f}-{times[-1]:.4f} s"
            )
        keep = slice(int(inside[0]), int(inside[-1]) + 1)
    region = _camera_visible_region(options)
    frames = [
        _camera_visible_frame_image(ods, channel=channel, detector=detector, frame_index=i)
        for i in range(*keep.indices(times.size))
    ]
    summed = summed_region_signal(np.stack(frames), region=region)
    background = int(options.get("background_frames", BACKGROUND_FRAMES_50KFPS))
    fluctuation = subtract_temporal_background(summed[:, None], window_frames=background)[:, 0]
    return times[keep], fluctuation, region


def _build_camera_visible_spectrogram(ods: Any, **options: Any) -> Spectrogram:
    """Time-frequency map of the camera intensity summed over one region.

    The published comparison puts this beside the magnetic probe's own
    spectrogram to show that the camera carries the same MHD component; the
    region is stated by the caller because which part of the image views the
    low-field side depends on the camera pose.
    """
    from vaft.process.fluctuation import compute_spectrogram

    time, signal, region = _camera_visible_region_signal(ods, **options)
    result = compute_spectrogram(
        time,
        signal,
        nperseg=int(options.get("nperseg", 50)),
        overlap=float(options.get("overlap", 0.5)),
        window=options.get("window", "hann"),
    )
    channel_name = _camera_visible_channel_name(ods, int(options.get("channel", 0)))
    where = "whole frame" if region is None else f"rows {region[0]}-{region[1]}, columns {region[2]}-{region[3]}"
    return Spectrogram.from_result(
        result,
        # Through the shared rule, like every other spectrogram here: a camera
        # analysed to 25 kHz whose content sits at 3-5 kHz otherwise renders
        # almost empty.
        max_frequency=_display_ceiling(result, options),
        cmap=options.get("cmap", "hot_r"),
        title=options.get("title", f"{channel_name} summed intensity -- {where}"),
        value_label="Intensity fluctuation",
    )


def _build_camera_visible_image_mhd_power(ods: Any, **options: Any) -> Image2D:
    """Normalised MHD-band power of every pixel, at one time.

    ``centre_frequency`` is the band centre; the published method takes it from
    a magnetic probe, which a camera-only product cannot supply, so when it is
    not given the camera's own dominant component in the search range stands in
    and the title says so.
    """
    from vaft.process.camera_fluctuation import (
        BACKGROUND_FRAMES_50KFPS,
        MHD_BAND_HALF_WIDTH_HZ,
        REFERENCE_SEARCH_RANGE_HZ,
        SPECTRAL_WINDOW_FRAMES_50KFPS,
        EMISSION_NORMALISATION_FRAMES_50KFPS,
        mhd_band_power,
        normalize_by_local_emission,
        pixelwise_spectrogram,
        subtract_temporal_background,
    )

    channel = int(options.get("channel", 0))
    detector = int(options.get("detector", 0))
    idx, resolved_time, _shape = _resolve_camera_visible_frame(
        ods, channel=channel, detector=detector, options=options
    )
    times = _camera_visible_frame_times(ods, channel=channel, detector=detector)
    background = int(options.get("background_frames", BACKGROUND_FRAMES_50KFPS))
    transform = int(options.get("window_frames", SPECTRAL_WINDOW_FRAMES_50KFPS))
    if times.size < transform:
        raise ValueError(
            f"a {transform}-frame transform needs {transform} frames; the record holds "
            f"{times.size}. Pass a shorter window_frames."
        )
    # Centred on the frame where the record allows it, and slid inwards rather
    # than truncated at either end: a frame near the start of a long movie has a
    # perfectly good window, it just is not centred on it.
    span = transform // 2 + background // 2 + 1
    first = min(max(0, idx - span), times.size - 1)
    last = max(min(times.size - 1, idx + span), 0)
    if last - first + 1 < transform:
        shortfall = transform - (last - first + 1)
        take_before = min(shortfall, first)
        first -= take_before
        last = min(times.size - 1, last + (shortfall - take_before))
    cube = _camera_visible_frame_window(
        ods, channel=channel, detector=detector, first=first, last=last
    )
    window_times = times[first : last + 1]
    fluctuation = subtract_temporal_background(cube, window_frames=background)
    spectrogram = pixelwise_spectrogram(
        fluctuation, window_times, window_frames=transform,
        overlap=float(options.get("overlap", 0.5)),
    )
    centre = options.get("centre_frequency")
    note = ""
    if centre is None:
        low, high = REFERENCE_SEARCH_RANGE_HZ
        band = (spectrogram.frequency >= low) & (spectrogram.frequency <= high)
        if not np.any(band):
            raise ValueError(
                "no frequency bin falls in the reference search range; pass centre_frequency="
            )
        summed = spectrogram.magnitude[band].reshape(int(np.count_nonzero(band)), -1).sum(axis=1)
        centre = float(spectrogram.frequency[band][int(np.argmax(summed))])
        note = " (camera's own dominant component; the published method takes it from a magnetic probe)"
    power = mhd_band_power(
        spectrogram,
        centre_frequency=float(centre),
        half_width=float(options.get("half_width", MHD_BAND_HALF_WIDTH_HZ)),
    )
    normalised = normalize_by_local_emission(
        power, cube, frame_time=window_times, power_time=spectrogram.time,
        window_frames=int(options.get("normalisation_frames", EMISSION_NORMALISATION_FRAMES_50KFPS)),
    )
    step = int(np.argmin(np.abs(spectrogram.time - resolved_time)))
    channel_name = _camera_visible_channel_name(ods, channel)
    title = options.get(
        "title",
        f"{channel_name} @ t={spectrogram.time[step]:.4f}s -- "
        f"{float(centre) / 1e3:.1f} kHz band power / local emission{note}",
    )
    return Image2D(
        values=normalised[step],
        value_label="Band power / local emission",
        title=title,
        cmap=options.get("cmap", "turbo"),
    )


RECIPES["camera_visible_image"] = CallableRecipe(
    builder=_build_camera_visible_image,
    description="One camera frame with optional overlays, including a same-shot equilibrium section.",
    reads=(*_CAMERA_FRAME_READS, "camera_visible.channel.{i}.name", *_EQUILIBRIUM_SLICE_READS, *_WALL_LIMITER_READS, *_PF_COIL_READS, *_PF_PASSIVE_READS, *_EFIT_CONSTRAINT_READS, *_geometry_reads("magnetics_geometry_poloidal")),
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper._resolve_camera_frame and the overlay helpers subscript the ODS; camera_projection_for reads the packaged pose by shot',
)
RECIPES["camera_visible_image_frame"] = CallableRecipe(
    builder=_build_camera_visible_image_frame,
    description="One FAST-camera frame, selected by frame_index or nearest time.",
    reads=(*_CAMERA_FRAME_READS, "camera_visible.channel.{i}.name"),
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper._resolve_camera_frame subscripts the ODS',
)
RECIPES["camera_visible_image_efit_overlay"] = CallableRecipe(
    builder=_build_camera_visible_image_efit_overlay,
    description="FAST-camera frame with the projected EFIT/wall overlay (requires shot=).",
    reads=RECIPES["camera_visible_image"].reads,
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_camera_visible_efit_overlay subscripts the ODS',
)
RECIPES["camera_visible_image_field_line"] = CallableRecipe(
    builder=_build_camera_visible_image_field_line,
    description="FAST-camera frame with a projected traced field line (requires shot=, r0=, z0=).",
    reads=RECIPES["camera_visible_image"].reads,
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_camera_visible_field_line_overlay subscripts the ODS',
)
RECIPES["camera_visible_image_vacuum_field_line"] = CallableRecipe(
    builder=_build_camera_visible_image_vacuum_field_line,
    description="FAST-camera frame with vacuum field lines traced from (R, Z) seeds at the frame's time.",
    reads=(*RECIPES["camera_visible_image"].reads, *RECIPES["startup_proxies_time"].reads),
    backend=OMAS_BOUND,
    reason='vaft.omas.process_wrapper.compute_camera_visible_vacuum_field_lines solves the vessel currents on a private copy of pf_active/pf_passive/wall/equilibrium/tf (_isolated_copy)',
)
RECIPES["camera_visible_animation_frames"] = CallableRecipe(
    builder=_build_camera_visible_animation_frames,
    description="Animate a sequence of FAST-camera frames on a shared color scale.",
    reads=_CAMERA_FRAME_READS,
    backend=NEUTRAL,
)
RECIPES["camera_visible_image_fluctuation"] = CallableRecipe(
    builder=_build_camera_visible_image_fluctuation,
    description="One FAST-camera frame with its local temporal background removed.",
    reads=(*_CAMERA_FRAME_READS, "camera_visible.channel.{i}.name"),
    backend=OMAS_BOUND,
    reason="vaft.omas.process_wrapper._resolve_camera_frame subscripts the ODS",
)
RECIPES["camera_visible_image_mhd_power"] = CallableRecipe(
    builder=_build_camera_visible_image_mhd_power,
    description="Per-pixel MHD-band power normalised by local emission, at one time.",
    reads=(*_CAMERA_FRAME_READS, "camera_visible.channel.{i}.name"),
    backend=OMAS_BOUND,
    reason="vaft.omas.process_wrapper._resolve_camera_frame subscripts the ODS",
)
RECIPES["camera_visible_spectrogram"] = CallableRecipe(
    builder=_build_camera_visible_spectrogram,
    description="Time-frequency map of the camera intensity summed over one image region.",
    reads=(*_CAMERA_FRAME_READS, "camera_visible.channel.{i}.name"),
    backend=NEUTRAL,
    windowed=True,
)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def _resolve_axis_display(
    canonical_unit, *, unit, subject, series_values, quantity=None
):
    """Resolve one axis through the shared display policy.

    ``unit="auto"`` needs data; with nothing plotted it falls back to the
    subject/quantity default rather than failing an empty-but-valid figure.
    """
    if unit == "auto" and not series_values:
        unit = None
    data = np.concatenate([np.ravel(v) for v in series_values]) if series_values else None
    return resolve_display(
        canonical_unit, unit=unit, subject=subject, quantity=quantity, data=data
    )


def _apply_display(trace: Series, *, x_scale: float, y_scale: float) -> Series:
    if x_scale == 1.0 and y_scale == 1.0:
        return trace
    return dataclasses.replace(
        trace,
        x=trace.x * x_scale,
        y=trace.y * y_scale,
        yerr=None if trace.yerr is None else trace.yerr * y_scale,
    )


def _entry_shot(entries) -> str | None:
    """The shot a figure may name, taken from the ODS's own pulse.

    Deliberately not the display label: :func:`normalize_entries` falls back to
    the container key when an ODS carries no ``dataset_description``, and
    printing that as ``#0`` would fabricate a shot number that reads like real
    VEST metadata.  A figure built from several entries names no shot at all --
    the legend distinguishes them.
    """
    if len(entries) != 1:
        return None
    pulse = _get(entries[0][1], "dataset_description.data_entry.pulse")
    return None if pulse is None else str(pulse)


def _decorated_title(heading: str, unit_label: str, entries) -> str:
    """``<Recipe title> [unit] #<shot>`` for a standalone figure.

    The heading is the recipe's own title rather than a synthesized
    subject/quantity pair: recipe titles are human-authored and already
    distinguish siblings that share a display unit (``w_mhd``/``w_mag``/
    ``w_tot`` are all ``[J]``).
    """
    return figure_title(heading, unit_label, shot=_entry_shot(entries))


def _weight(ods: Any, template: str, index: int) -> float:
    if not template:
        return 1.0
    values = _get(ods, template.format(i=index))
    if values is None:
        return 1.0
    return float(np.sum(np.abs(np.asarray(values, dtype=float))))


def _divisor(ods: Any, path: str) -> float:
    """Read a scalar ODS value for dividing a trace; 1.0 when absent or zero."""
    if not path:
        return 1.0
    value = _get(ods, path)
    if value is None:
        return 1.0
    value = float(np.asarray(value, dtype=float).ravel()[0])
    return value if value != 0.0 else 1.0


def _validity_of(ods: Any, y_path: str, index: int | None = None):
    """Read the IMAS validity metadata sitting beside a signal node.

    Returns ``(channel_code, per_sample_mask)``.  IMAS stores the channel flag
    in ``<node>.validity`` (0 valid, negative invalid) and the per-sample form
    in ``<node>.validity_timed``.  Plotting reads these; it never computes
    them.
    """
    base = y_path[: -len(".data")] if y_path.endswith(".data") else None
    if base is None:
        return None, None
    code = _get(ods, f"{base}.validity".format(i=index))
    timed = _array(ods, f"{base}.validity_timed".format(i=index))
    mask = None if timed is None else np.asarray(timed) >= VALIDITY_VALID
    return (None if code is None else int(code)), mask


def _uncertainty_of(ods: Any, y_path: str, index: int | None = None, size: int = 0):
    """Read stored uncertainty beside a signal node, as IMAS spells it.

    ``<node>_error_upper`` and ``<node>_error_lower``.  An upper bound alone --
    or a lower bound whose shape does not match the trace -- is treated as
    symmetric.  Plotting renders what is stored and never invents a spread, so
    an absent node yields ``None`` rather than a guess.
    """
    upper = _array(ods, f"{y_path}_error_upper".format(i=index))
    if upper is None:
        return None
    lower = _array(ods, f"{y_path}_error_lower".format(i=index))
    if upper.ndim != 1 or upper.size != size:
        return None
    if lower is None or lower.ndim != 1 or lower.size != size:
        return upper
    return np.vstack([np.abs(lower), np.abs(upper)])


def _channel_profile_spread(upper: Sequence[float], lower: Sequence[float], order: np.ndarray):
    """One point per channel's ``_error_upper``/``_error_lower``, as ``Series.yerr``.

    ``None`` when no channel stores an upper bound -- plotting never invents a
    spread.  A point whose channel stores none keeps NaN (no bar, not a zero
    bar).  The lower bound is used where stored and falls back to the upper
    one, as in :func:`_uncertainty_of`; with no lower bound anywhere the
    spread is symmetric.
    """
    upper_array = np.abs(np.asarray(upper, dtype=float)[order])
    lower_array = np.abs(np.asarray(lower, dtype=float)[order])
    if not np.isfinite(upper_array).any():
        return None
    if not np.isfinite(lower_array).any():
        return upper_array
    return np.vstack([np.where(np.isfinite(lower_array), lower_array, upper_array), upper_array])


def _slice_uncertainty(ods: Any, y_path: str, indices, size: int):
    """Gather ``<node>_error_upper`` across time slices into one array."""
    values = []
    for index in indices:
        raw = _get(ods, f"{y_path}_error_upper".format(i=index))
        if raw is None:
            values.append(np.nan)
        else:
            flat = np.asarray(raw, dtype=float).ravel()
            values.append(float(flat[0]) if flat.size else np.nan)
    spread = np.asarray(values, dtype=float)
    if spread.size != size or np.all(np.isnan(spread)):
        return None
    return np.nan_to_num(spread, nan=0.0)


#: The segment of a path naming which processed line of a channel is read.
_LINE_SEGMENT = re.compile(r"\.processed_line\.\d+\.")

#: The public options that pick a spectral line.  ``emission=`` names the
#: physics; ``line_index=`` is the storage-level escape hatch beneath it.
EMISSION_OPTIONS = ("emission", "line_index")

#: ``emission=`` value that draws every processed line of every channel.
EMISSION_ALL = "all"


def _reads_processed_line(recipe: Any) -> bool:
    """Whether a recipe draws one of a channel's processed spectral lines."""
    if isinstance(recipe, PanelRecipe):
        return any(_reads_processed_line(RECIPES.get(name)) for name in recipe.members)
    return ".processed_line." in (getattr(recipe, "y_path", "") or "")


def _with_line(path: str, line: int | None) -> str:
    """``path`` rewritten to read spectral line ``line`` of its channel.

    The registry stores the real default path rather than a placeholder,
    because availability checks, uncertainty and validity reads each format
    that path themselves and a placeholder none of them knew about would fail
    in every one.  Substituting here keeps all of them working and makes the
    whole mechanism a no-op unless a caller asks for a line.
    """
    if line is None:
        return path
    return _LINE_SEGMENT.sub(f".processed_line.{line}.", path, count=1)


def _default_line(y_path: str) -> int | None:
    """The line a recipe reads when nothing was selected."""
    found = _LINE_SEGMENT.search(y_path)
    return int(found.group(0).split(".")[2]) if found else None


def _line_label_path(y_path: str, line: int) -> str:
    """Where the label of one channel's spectral line is stored."""
    head = y_path.split(".processed_line.")[0]
    return f"{head}.processed_line.{line}.label"


def _line_labels(ods: Any, y_path: str, index: int) -> list[str]:
    """Every stored label of one channel's processed lines, in ODS order."""
    head = y_path.split(".processed_line.")[0].format(i=index)
    labels = []
    for line in range(_count(ods, f"{head}.processed_line")):
        value = _get(ods, f"{head}.processed_line.{line}.label")
        labels.append("" if value is None else str(value))
    return labels


def _emission_options(options: dict) -> tuple[Any, Any]:
    """Read ``emission=`` and ``line_index=``, which are alternatives."""
    emission = options.pop("emission", None)
    line_index = options.pop("line_index", None)
    if emission is not None and line_index is not None:
        raise TypeError(
            "pass either emission= or line_index=, not both; emission= names "
            "the species and line_index= the position in the stored array"
        )
    return emission, line_index


def _resolve_emission(
    ods: Any,
    recipe: LineRecipe,
    indices: Sequence[int],
    emission: Any,
    line_index: Any,
) -> list[tuple[int, int | None]]:
    """Pair each selected channel with the spectral lines to draw from it.

    A channel can record several lines -- VEST's versatile filterscope carries
    seven -- and one selector may legitimately match several of them, on one
    channel or across channels: ``emission="Carbon"`` names two lines, and
    H-alpha is measured twice at different digitizer rates.  So this resolves
    to ``(channel, line)`` pairs rather than rewriting a single path, which
    could only ever have meant "line n of every channel".

    The contract follows :func:`_resolve_selection`: order is preserved,
    repeats collapse to their first appearance, and anything unresolved raises
    naming what the input actually holds.  Fuzzy matching would let a typo
    quietly plot a different species.
    """
    if not _reads_processed_line(recipe):
        return [(index, None) for index in indices]
    if emission is None and line_index is None:
        default = _default_line(recipe.y_path)
        return [(index, default) for index in indices]

    labels_by_channel = {index: _line_labels(ods, recipe.y_path, index) for index in indices}
    known = [label for labels in labels_by_channel.values() for label in labels if label]
    container = _container_of(recipe.y_path, "{i}")

    if line_index is not None:
        if isinstance(line_index, (bool, np.bool_)) or not isinstance(
            line_index, (int, np.integer)
        ):
            raise TypeError(
                f"line_index= must be an integer position; got {line_index!r}. "
                "Use emission= to select a line by species."
            )
        wanted = int(line_index)
        if wanted < 0:
            raise ValueError(f"line_index= must be non-negative; got {wanted}")
        pairs = [
            (index, wanted)
            for index in indices
            if wanted < len(labels_by_channel[index])
        ]
        if not pairs:
            raise ValueError(
                f"no channel of {container} records a spectral line at index "
                f"{wanted}; available {describe_available(known)}"
            )
        return pairs

    if isinstance(emission, str) and emission == EMISSION_ALL:
        pairs = [
            (index, line)
            for index in indices
            for line in range(len(labels_by_channel[index]))
        ]
        if not pairs:
            raise ValueError(f"no channel of {container} records a processed spectral line")
        return pairs
    if isinstance(emission, str):
        terms: list[Any] = [emission]
    elif isinstance(emission, (bool, np.bool_)) or not isinstance(emission, Iterable):
        raise TypeError(
            f"emission= must be a species or line name; got {emission!r}"
        )
    else:
        terms = list(emission)
    if not terms:
        # An empty selection is not "everything": it would draw an empty figure
        # and present it as the answer, which is what this resolver refuses.
        raise ValueError(
            f"emission= selected nothing for {container}; "
            f"available {describe_available(known)}"
        )
    pairs: list[tuple[int, int]] = []
    for text in terms:
        if not isinstance(text, str):
            raise TypeError(
                f"emission= must be a species or line name; got {text!r}"
            )
        term = parse_emission_term(text)
        hits: list[tuple[int, int]] = []
        for index in indices:
            for line, label in enumerate(labels_by_channel[index]):
                # The stored label is always a valid selector: it is what the
                # error messages list, so passing one back must work, and it
                # is the only way to reach a label following no convention.
                if label and label == text:
                    hits.append((index, line))
                    continue
                identity = parse_line_label(label)
                if identity is not None and term is not None and matches(term, identity):
                    hits.append((index, line))
        if not hits:
            if term is None:
                raise ValueError(
                    f"unknown emission {text!r} for {container}; "
                    f"available {describe_available(known)}"
                )
            raise ValueError(
                f"no {format_species(term.species)} line is recorded in this "
                f"input; available {describe_available(known)}"
            )
        pairs.extend(hits)
    return list(dict.fromkeys(pairs))


def _abscissa_values(
    ods: Any,
    abscissa: Abscissa,
    *,
    size: int,
    index: int | None = None,
    indices: Sequence[int] | None = None,
    line: Any = None,
) -> np.ndarray | None:
    """One trace's abscissa, or ``None`` when this input cannot supply it.

    A slice-indexed recipe gathers a per-slice sibling the same way it
    gathers its ordinate; everything else reads the axis whole.  The result
    is always length-checked against the ordinate: a sibling on another grid
    is not an abscissa, it is a different measurement.
    """
    if abscissa.name == "index":
        return np.arange(size, dtype=float)
    if not abscissa.paths:
        return None
    paths = tuple(_with_line(path, line) for path in abscissa.paths)
    if indices is not None and any("{i}" in path for path in paths):
        gathered = []
        for slice_index in indices:
            raw = _first_time(ods, paths, i=slice_index)
            if raw is None:
                raw = _get(ods, paths[0].format(i=slice_index))
            try:
                gathered.append(float(np.asarray(raw, dtype=float).ravel()[0]))
            except (IndexError, TypeError, ValueError):
                gathered.append(np.nan)
        values = np.asarray(gathered, dtype=float)
    else:
        values = _first_time(ods, paths, i=index) if index is not None else _first_time(ods, paths)
    if values is None or values.ndim != 1 or values.size != size:
        return None
    return values


def _build_passive_current(ods: Any, *, channels: Any = None, **_: Any) -> LineSeries:
    """Eddy current in the passive structure, summed over loops by default.

    VEST's vessel is discretised into 950 loops.  Drawing them individually is
    unreadable and, for the startup question this answers -- how much current
    the vessel carries against the coils -- the sum is the physical quantity.
    Pass ``channels=`` to inspect individual loops instead.
    """
    time = _array(ods, "pf_passive.time")
    if time is None:
        raise ValueError(
            "pf_passive.time is not available; solve the eddy currents first "
            "with vaft.omas.compute_eddy_currents(ods, [], [])"
        )
    indices = _resolve_selection(ods, "pf_passive.loop.{i}.current", channels)
    if not indices:
        raise ValueError("no passive loop carries a current")

    traces: list[Series] = []
    if channels is None:
        total = None
        for index in indices:
            current = _array(ods, f"pf_passive.loop.{index}.current")
            if current is None or current.shape != time.shape:
                continue
            total = current.copy() if total is None else total + current
        if total is None:
            raise ValueError("no passive loop current matches the pf_passive time base")
        # solve_eddy_currents falls back inv -> pinv -> an all-NaN array and only
        # prints; a silent NaN panel would look like "no eddy current" rather
        # than a failed solve.
        if not np.isfinite(total).any():
            raise ValueError(
                "the eddy-current solution is entirely non-finite; the impedance "
                "matrix was singular and solve_eddy_currents fell back to NaN"
            )
        traces.append(Series(x=time, y=total, label=f"Total ({len(indices)} loops)"))
    else:
        for index in indices:
            current = _array(ods, f"pf_passive.loop.{index}.current")
            if current is None or current.shape != time.shape:
                continue
            traces.append(
                Series(
                    x=time, y=current, index=index,
                    # Loops share a wall-segment name, so the name alone gives
                    # every selected loop the same legend entry.
                    label=(
                        f"{_channel_label(ods, 'pf_passive.loop.{i}.name', index, 'loop')}"
                        f" [{index}]"
                    ),
                )
            )
    return LineSeries(
        series=tuple(traces),
        x_label="Time", x_unit="s",
        y_label="Eddy Current", y_unit="A",
        title="Passive Structure Current",
    )


# ---------------------------------------------------------------------------
# current_overview_reconstruction: I_p measured and reconstructed, PF
# coil currents and the eddy currents on one time axis, in kA.
# ---------------------------------------------------------------------------

#: How a reconstructed slice is drawn for each convergence verdict: filled
#: where the solver's evidence says it converged, a cross where it says the
#: slice must not be trusted, hollow where no evidence was left at all.
_SLICE_VERDICT_MARKERS: tuple[tuple[str, str, Mapping[str, Any]], ...] = (
    ("converged", "EFIT converged", {"marker": "o", "markersize": 5}),
    ("not_converged", "EFIT not converged", {"marker": "x", "markersize": 6, "mew": 1.5}),
    ("unknown", "EFIT (convergence unknown)", {"marker": "o", "markersize": 5, "fillstyle": "none"}),
)


def _slice_convergence(ods: Any, index: int) -> str:
    """``converged``, ``not_converged`` or ``unknown`` for one equilibrium slice.

    The verdict is :func:`vaft.validation.equilibrium.verify_convergence`'s,
    which reads through :mod:`vaft.ods_access` only: ``pass`` and ``warn``
    (the iteration cap was hit or the exit tolerance missed, while the
    acceptance test held) count as converged, ``fail`` as not.  That verdict
    already weighs ``code.output_flag``, so ``not_available`` means no run
    flag either, and the slice is shown as unknown rather than guessed.
    """
    from vaft.validation.equilibrium import verify_convergence
    from vaft.validation.model import ValidationStatus

    status = verify_convergence(ods, time_slice=index)["status"]
    if status in (ValidationStatus.PASS, ValidationStatus.WARN):
        return "converged"
    if status == ValidationStatus.FAIL:
        return "not_converged"
    return "unknown"


def _reconstructed_ip_points(ods: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The reconstructed I_p [A] at each slice's own time, by convergence verdict.

    A slice is placed at ``time_slice[i].time`` when it stores one and at
    ``equilibrium.time[i]`` only when that array has one entry per slice, so a
    point never lands at another slice's time.
    """
    count = _count(ods, "equilibrium.time_slice")
    times = _array(ods, "equilibrium.time")
    shared = times if times is not None and times.ndim == 1 and times.size == count else None
    points: dict[str, list[tuple[float, float]]] = {key: [] for key, _, _ in _SLICE_VERDICT_MARKERS}
    for index in range(count):
        ip = _get(ods, f"equilibrium.time_slice.{index}.global_quantities.ip")
        own = _get(ods, f"equilibrium.time_slice.{index}.time")
        when = own if own is not None else (None if shared is None else shared[index])
        if ip is None or when is None:
            continue
        ip, when = float(np.asarray(ip, dtype=float).ravel()[0]), float(np.asarray(when, dtype=float).ravel()[0])
        if np.isfinite(ip) and np.isfinite(when):
            points[_slice_convergence(ods, index)].append((when, ip))
    out = {}
    for key, pairs in points.items():
        if pairs:
            pairs.sort()
            out[key] = (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
    return out


def _windowed(series: Series, window: tuple[float, float] | None) -> Series | None:
    """``series`` cut to ``window`` (inclusive), or ``None`` when nothing is left."""
    if window is None:
        return series
    keep = (series.x >= window[0]) & (series.x <= window[1])
    if not keep.any():
        return None
    # Every per-sample array is cut with x and y, or the trace rejects itself.
    yerr = None if series.yerr is None else np.asarray(series.yerr)[..., keep]
    mask = None if series.valid_mask is None else series.valid_mask[keep]
    return dataclasses.replace(series, x=series.x[keep], y=series.y[keep], yerr=yerr, valid_mask=mask)


#: The legend style of the stacked overview: compact, unframed, at half the
#: format's type size (resolved by the line renderer, never below 7 pt).
_OVERVIEW_LEGEND: Mapping[str, Any] = {
    "fontsize_scale": 0.5, "frameon": False, "handlelength": 1.2,
    "labelspacing": 0.2, "columnspacing": 1.0, "borderaxespad": 0.4,
}

#: Fraction of its peak a current must exceed to count as driven: the plasma
#: current against its own peak, the PF coils against the largest coil's.
_DISCHARGE_ACTIVE_FRACTION = 0.10
#: Margin either side of the driven span, as a fraction of it.
_DISCHARGE_MARGIN = 0.05


def _discharge_window(ip: Series, coils: Sequence[Series]) -> tuple[float, float] | None:
    """The span the coils and the plasma are driven, with a margin; ``None`` if none.

    A record holds long quiet stretches before the first coil fires and after
    the plasma has gone, which squeeze the discharge into a sliver of the
    axis.  The span runs from the first sample any PF coil carries more than
    :data:`_DISCHARGE_ACTIVE_FRACTION` of the largest coil's peak, or the
    plasma more than that fraction of its own, to the last such sample, and
    is widened by :data:`_DISCHARGE_MARGIN` either side.  Offsets that never
    return to zero stay below the threshold, so they do not stretch it.
    """
    starts, ends = [], []
    for traces in ((ip,), tuple(coils)):
        peak = max((float(np.nanmax(np.abs(t.y))) for t in traces if np.isfinite(t.y).any()), default=0.0)
        if not peak > 0.0:
            continue
        for trace in traces:
            active = np.abs(np.nan_to_num(trace.y)) > _DISCHARGE_ACTIVE_FRACTION * peak
            if active.any():
                starts.append(float(trace.x[active][0]))
                ends.append(float(trace.x[active][-1]))
    if not starts:
        return None
    low, high = min(starts), max(ends)
    if not high > low:
        return None
    margin = _DISCHARGE_MARGIN * (high - low)
    return (low - margin, high + margin)


def _build_current_overview_reconstruction(ods: Any, **options: Any) -> Panels:
    """I_p (measured and every EFIT slice), PF coil currents and eddy currents in kA.

    Panel 1 draws the Rogowski I_p and, as markers at each slice's time, the
    I_p each reconstruction converged to, split by the solver's convergence
    verdict.  Panel 2 is each PF coil's current as stored, per turn as
    ``pf_coil_time_current`` draws it; coils that carry no current at all in
    the shot are left out.  Panel 3 draws the eddy total, with every passive
    loop faint against a right-hand axis of its own.
    ``orientation=`` signs panel 1 as ``plasma_current_time`` does (the
    measured trace decides, the reconstruction follows); ``time_range=`` cuts
    every panel to a window and makes it the axis, and without it the window
    is the discharge (:func:`_discharge_window`).
    """
    orientation = options.get("orientation", "intuitive")
    window = _range_option(options, "time_range")
    kilo = 1.0e-3

    # --- I_p -----------------------------------------------------------------
    ip = _array(ods, "magnetics.ip.0.data")
    ip_time = _first_time(ods, ("magnetics.ip.0.time", *_MAGNETICS_TIME))
    if ip is None or ip_time is None or ip.shape != ip_time.shape:
        raise ValueError("magnetics.ip.0.data with a matching time base is required")
    measured = Series(x=ip_time, y=ip * kilo, label="Measured",
                      style={"color": "role:measured", "lw": 1.3})
    oriented, flipped = _orient((measured,), orientation)
    sign = -1.0 if flipped else 1.0
    # Without an equilibrium (EFIT not run on the shot) the panel is the
    # measured current alone; the markers are added once the window is known.
    points = _reconstructed_ip_points(ods) if _count(ods, "equilibrium.time_slice") else {}

    # --- PF coil currents -------------------------------------------------------
    coil_traces: list[Series] = []
    for index in range(_count(ods, "pf_active.coil")):
        current = _array(ods, f"pf_active.coil.{index}.current.data")
        time = _first_time(ods, ("pf_active.coil.{i}.current.time", "pf_active.time"), i=index)
        if current is None or time is None or current.shape != time.shape:
            continue
        name = _channel_label(ods, "pf_active.coil.{i}.name", index, f"coil {index}")
        if not np.any(np.nan_to_num(current)):
            continue  # a coil the shot never energised: a flat line and a legend entry
        coil_traces.append(Series(
            x=time, y=current * kilo, label=name, index=index,
            style={"color": palette(len(coil_traces)), "lw": 1.3},
        ))
    if not coil_traces:
        raise ValueError("no PF coil carries a current with a matching time base")

    # --- eddy currents ----------------------------------------------------------
    passive_time = _array(ods, "pf_passive.time")
    if passive_time is None:
        raise ValueError(
            "pf_passive.time is not available; solve the eddy currents first "
            "with vaft.omas.compute_eddy_currents(ods, [], [])"
        )
    loops: list[Series] = []
    total = np.zeros_like(passive_time, dtype=float)
    finite = np.zeros(passive_time.shape, dtype=bool)
    for index in range(_count(ods, "pf_passive.loop")):
        current = _array(ods, f"pf_passive.loop.{index}.current")
        if current is None or current.shape != passive_time.shape:
            continue
        # A sample one loop lacks is left out of the total, not allowed to
        # blank it; the total is missing only where no loop has a value.
        total = total + np.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0)
        finite |= np.isfinite(current)
        # One loop carries ~1% of the total, so the loops are drawn against a
        # right-hand axis of their own; on the total's scale they collapse onto
        # zero.  The first one names them all in the legend.
        loops.append(Series(x=passive_time, y=current * kilo,
                            label="" if loops else "Each loop (right axis)", index=index,
                            secondary=True,
                            style={"color": "emphasis:faint", "alpha": 0.15, "lw": 0.5}))
    if not loops:
        raise ValueError("no passive loop current matches the pf_passive time base")
    total = np.where(finite, total, np.nan)
    if not finite.any():
        raise ValueError(
            "the eddy-current solution is entirely non-finite; the impedance "
            "matrix was singular and solve_eddy_currents fell back to NaN"
        )
    # The total is the line the faint loops are read against, drawn as the
    # panel's reference; widths match the other panels' traces.
    eddy = [*loops, Series(x=passive_time, y=total * kilo, label=f"Total ({len(loops)} loops)",
                           style={"color": "role:reference", "lw": 1.5})]

    asked = window is not None
    if window is None:
        window = _discharge_window(oriented[0], coil_traces)
    ip_series: list[Series] = [oriented[0]]
    for key, label, marker in _SLICE_VERDICT_MARKERS:
        if key not in points:
            continue
        when, value = points[key]
        if window is not None:
            inside = (when >= window[0]) & (when <= window[1])
            when, value = when[inside], value[inside]
        if not when.size:
            continue
        # Drawn beside the measurement rather than in a role of it: a role
        # replaces the label with the role's name, and the three verdicts must
        # stay distinguishable.  The sign follows the measured trace's, and the
        # count is of the slices drawn.
        ip_series.append(Series(
            x=when, y=sign * value * kilo, label=f"{label} (n={when.size})",
            style={"color": "role:reconstructed", "linestyle": "none", **marker},
        ))
    panels_series = []
    for traces in (ip_series, coil_traces, eddy):
        kept = [cut for cut in (_windowed(trace, window) for trace in traces) if cut is not None]
        if not kept:
            where = f"time_range={window}" if asked else f"the discharge window {window}"
            raise ValueError(
                f"{where} holds none of a panel's samples"
                + ("" if asked else "; pass time_range= to choose the window")
            )
        panels_series.append(tuple(kept))
    if window is None:
        # Clipped to the data: the shared axis spans what the three panels hold.
        spans = [(float(np.nanmin(s.x)), float(np.nanmax(s.x))) for traces in panels_series for s in traces]
        limits = (min(a for a, _ in spans), max(b for _, b in spans))
        if not limits[1] > limits[0]:
            limits = None
    else:
        limits = window

    pulse = _get(ods, "dataset_description.data_entry.pulse")
    shot = "" if pulse is None else f" #{pulse}"
    return Panels(
        models=(
            LineSeries(series=panels_series[0], x_label="Time", x_unit="s",
                       y_label=r"$I_\mathrm{p}$", y_unit="kA", x_limits=limits),
            LineSeries(series=panels_series[1], x_label="Time", x_unit="s",
                       y_label=r"$I_\mathrm{PF}$", y_unit="kA", x_limits=limits),
            LineSeries(series=panels_series[2], x_label="Time", x_unit="s",
                       y_label=r"$I_\mathrm{eddy}$", y_unit="kA", x_limits=limits,
                       secondary_y_label="per loop", secondary_y_unit="kA"),
        ),
        ncols=1, share_x=True, share_legend=False,
        # Each legend in the corner a discharge leaves empty -- before
        # breakdown for I_p and the eddy currents, after the swing for PF --
        # at half the format's type size.  The eddy legend is forced on: the
        # policy can drop one of so few entries, which would leave the faint
        # loops on the right axis unexplained.
        member_styles=(
            {"legend_placement": {**_OVERVIEW_LEGEND, "loc": "upper left"}},
            {"legend_placement": {**_OVERVIEW_LEGEND, "loc": "upper right", "ncol": 2}},
            {"legend": True, "legend_placement": {**_OVERVIEW_LEGEND, "loc": "upper left"}},
        ),
        # A column beside a cross-section on a slide; the right-hand eddy
        # scale would otherwise pull the title off the time axis.
        max_width_in=6.5,
        title_over_axes=True,
        suptitle=f"Plasma, PF and eddy currents{shot}" + (" (I_p sign flipped)" if flipped else ""),
    )




def _build_line_traces(
    ods: Any,
    recipe: LineRecipe,
    *,
    entry_label: str,
    selection: Any = None,
    emission: Any = None,
    line_index: Any = None,
    abscissa: Abscissa | None = None,
    resolved: list[str] | None = None,
    validity: Any = None,
) -> list[Series]:
    """Extract traces in IMAS canonical units; display scaling happens later.

    Every trace comes back with ``x`` on ``abscissa`` (the recipe's own time
    axis by default) or, when this input cannot supply it, on the sample
    index -- which :func:`_build_line_series` then says on the axis rather
    than labelling an index as a time.
    """
    value_scale = recipe.scale
    abscissa = abscissa or _abscissa_of(recipe, "time")

    def note(name: str) -> None:
        """Record what a trace's abscissa turned out to be, for the label."""
        if resolved is not None:
            resolved.append(name)

    if recipe.index in ("time_slice", "time_slice_mean"):
        indices = _resolve_indices(ods, recipe.y_path, None)
        values = []
        for index in indices:
            raw = _get(ods, recipe.y_path.format(i=index))
            if raw is None:
                values.append(np.nan)
            elif recipe.index == "time_slice_mean":
                values.append(float(np.nanmean(np.asarray(raw, dtype=float))))
            else:
                values.append(float(np.asarray(raw, dtype=float).ravel()[0]))
        if not values:
            return []
        y = np.asarray(values, dtype=float)
        time = _abscissa_values(ods, abscissa, size=y.size, indices=indices)
        note(abscissa.name if time is not None else "index")
        if time is None:
            time = np.arange(y.size, dtype=float)
        # Slice-indexed scalars carry their uncertainty per slice, so gather it
        # the same way the values themselves were gathered.
        spread = _slice_uncertainty(ods, recipe.y_path, indices, y.size)
        return [
            Series(
                x=time, y=y * value_scale, label=entry_label, entry=entry_label,
                yerr=None if spread is None else spread * abs(value_scale),
            )
        ]

    if recipe.index == "channel":
        indices = _resolve_selection(
            ods, recipe.y_path, selection, fallbacks=recipe.fallback_y_paths
        )
        container = _container_of(recipe.y_path, "{i}")
        r_all, z_all = _channel_positions(ods, container, _count(ods, container))
        pairs = _resolve_emission(ods, recipe, indices, emission, line_index)
        # "Versatile Filterscope" does not say which of its seven lines a trace
        # is, so name the line whenever the caller chose one.
        name_the_line = emission is not None or line_index is not None
        traces = []
        per_trace: list[str] = []
        for index, line in pairs:
            y_path = _with_line(recipe.y_path, line)
            fallback_paths = tuple(
                _with_line(path, line) for path in recipe.fallback_y_paths
            )
            x_paths = tuple(_with_line(path, line) for path in recipe.x_paths)
            try:
                y = _first_array(
                    ods, (y_path, *fallback_paths), i=index
                )
            except ValueError:
                # e.g. a channel with several real energy bands: skip it so one
                # odd channel does not abort a whole multi-channel figure.
                continue
            # IMAS arrays may include placeholder scalar values (commonly
            # ``nan``) for unpopulated channels.  They are data values, but
            # not time series, and ``Series`` correctly refuses to render
            # them.  Ignore those placeholders while retaining the valid
            # channels in the same IDS.
            if y is None or y.ndim != 1:
                continue
            per_channel = (
                dataclasses.replace(abscissa, paths=x_paths)
                if abscissa.name == "time" else abscissa
            )
            time = _abscissa_values(ods, per_channel, size=y.size, index=index, line=line)
            per_trace.append(abscissa.name if time is not None else "index")
            if time is None:
                time = np.arange(y.size, dtype=float)
            code, mask = _validity_of(ods, y_path, index)
            spread = _uncertainty_of(ods, y_path, index, y.size)
            r_i = float(r_all[index]) if index < r_all.size else float("nan")
            z_i = float(z_all[index]) if index < z_all.size else float("nan")
            has_position = bool(np.isfinite(r_i) and np.isfinite(z_i))
            # The canonical channel label is index + position; a channel with
            # no stored geometry keeps its identifier.
            channel = (
                channel_label(index, r_i, z_i) if has_position
                else _channel_label(ods, recipe.label_path, index, f"#{index}")
            )
            if name_the_line and line is not None:
                stored = _get(ods, _line_label_path(recipe.y_path, line).format(i=index))
                if stored:
                    channel = f"{channel} {stored}"
            traces.append(
                Series(
                    x=time,
                    y=y * value_scale * _weight(ods, _with_line(recipe.weight_path, line), index),
                    label=channel,
                    yerr=None if spread is None else spread * abs(value_scale),
                    validity=code,
                    valid_mask=mask,
                    entry=entry_label,
                    channel=channel,
                    position=(r_i, z_i) if has_position else None,
                    index=index,
                )
            )
        # The abscissa is decided by the traces that are drawn: a channel the
        # selection preset drops takes its own failed reading with it, rather
        # than putting every surviving channel on a sample index.
        kept = _keep_by_signal(traces, selection, validity)
        drawn = {id(trace) for trace in kept}
        for trace, name in zip(traces, per_trace):
            if id(trace) in drawn:
                note(name)
        return kept

    y = _array(ods, recipe.y_path)
    if y is None:
        return []
    time = _abscissa_values(ods, abscissa, size=y.size)
    note(abscissa.name if time is not None else "index")
    if time is None:
        time = np.arange(y.size, dtype=float)
    y = y / _divisor(ods, recipe.divide_by_path)
    code, mask = _validity_of(ods, recipe.y_path)
    spread = _uncertainty_of(ods, recipe.y_path, None, y.size)
    return [
        Series(
            x=time, y=y * value_scale, label=entry_label,
            yerr=None if spread is None else spread * abs(value_scale),
            validity=code, valid_mask=mask, entry=entry_label,
        )
    ]


#: Diagnostic time plots that an equilibrium reconstruction also predicts, and
#: the constraint family that stores the prediction.
#: A scalar family has one node per slice; an array family has one node per
#: channel, matched to the diagnostic channel by its ``source`` identifier.
SYNTHETIC_CONSTRAINTS: dict[str, tuple[str, bool]] = {
    "plasma_current_time": ("ip", False),
    "diamagnetic_flux_time": ("diamagnetic_flux", False),
    "flux_loop_time_flux": ("flux_loop", True),
    "b_field_probe_time_field": ("bpol_probe", True),
}

SYNTHETIC_MODES = ("equilibrium", "both")

#: Every slice-indexed equilibrium scalar is stored on the same slice grid as
#: the plasma current, so it can be drawn against it -- the operational space
#: a shot is judged in -- with no interpolation anywhere.  The
#: current itself is left out: a quantity against itself says nothing.
_EQUILIBRIUM_IP_ABSCISSA = (
    Abscissa(
        "ip",
        ("equilibrium.time_slice.{i}.global_quantities.ip",),
        "Plasma Current",
        "A",
    ),
)

for _name, _recipe in list(RECIPES.items()):
    if (
        isinstance(_recipe, LineRecipe)
        and _recipe.index == "time_slice"
        and _recipe.y_path.startswith("equilibrium.time_slice")
        and _name != "equilibrium_time_plasma_current"
    ):
        RECIPES[_name] = dataclasses.replace(_recipe, abscissae=_EQUILIBRIUM_IP_ABSCISSA)
del _name, _recipe


def _synthetic_option(options: Mapping[str, Any], name: str) -> str | None:
    """Validate ``synthetic=``: which prediction to overlay, if any."""
    synthetic = options.get("synthetic")
    if synthetic in (None, False):
        return None
    if synthetic is True:
        synthetic = "equilibrium"
    if synthetic not in SYNTHETIC_MODES:
        raise ValueError(
            f"synthetic must be one of {', '.join(SYNTHETIC_MODES)} or None; got {synthetic!r}"
        )
    if name not in SYNTHETIC_CONSTRAINTS:
        supported = ", ".join(sorted(SYNTHETIC_CONSTRAINTS))
        raise ValueError(
            f"synthetic overlay is unsupported for {name!r}: no equilibrium "
            f"constraint predicts it. Supported: {supported}"
        )
    return str(synthetic)


def _constraint_slices(ods: Any) -> list[tuple[int, float]]:
    """``(slice index, time)`` of every stored equilibrium slice with a time."""
    total = _count(ods, "equilibrium.time_slice")
    slices = []
    for index in range(total):
        time = _get(ods, f"equilibrium.time_slice.{index}.time")
        if time is None:
            continue
        try:
            slices.append((index, float(np.asarray(time, dtype=float).ravel()[0])))
        except (IndexError, TypeError, ValueError):
            continue
    return slices


def _finite_scalar(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        value = float(np.asarray(raw, dtype=float).ravel()[0])
    except (IndexError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _constraint_index(
    ods: Any, family: str, per_channel: bool, leaf: str
) -> dict[str | None, tuple[np.ndarray, np.ndarray]]:
    """``{source: (times, values)}`` of ``leaf`` for one family, in one pass.

    Every slice and every constraint node is visited exactly once, whatever
    the number of channels that later ask for their values.  A per-channel
    family is keyed by its ``source`` identifier rather than by position, so
    a constraint table that lists channels in a different order from the
    diagnostic still lands on the right trace; a scalar family is keyed by
    ``None``.  Slices where the leaf is absent or non-finite contribute
    nothing: a reconstruction exists only where the solver wrote one.
    """
    gathered: dict[str | None, tuple[list[float], list[float]]] = {}
    ambiguous: set[str | None] = set()
    for index, time in _constraint_slices(ods):
        base = f"equilibrium.time_slice.{index}.constraints.{family}"
        nodes = (
            [(str(_get(ods, f"{base}.{j}.source", "")), f"{base}.{j}") for j in range(_count(ods, base))]
            if per_channel
            else [(None, base)]
        )
        seen: set[str | None] = set()
        for source, node in nodes:
            # Two constraints naming one source on one slice cannot be told
            # apart by identifier; neither may claim a channel's trace.
            if source in seen:
                ambiguous.add(source)
            seen.add(source)
            value = _finite_scalar(_get(ods, f"{node}.{leaf}"))
            if value is None:
                continue
            times, values = gathered.setdefault(source, ([], []))
            times.append(time)
            values.append(value)
    return {
        source: (np.asarray(times, dtype=float), np.asarray(values, dtype=float))
        for source, (times, values) in gathered.items()
        if source not in ambiguous
    }


def has_synthetic_values(ods: Any, name: str) -> bool:
    """Whether any slice stores a finite reconstruction for plot ``name``."""
    family, per_channel = SYNTHETIC_CONSTRAINTS[name]
    return bool(_constraint_index(ods, family, per_channel, "reconstructed"))


def _synthetic_traces(
    ods: Any, name: str, recipe: LineRecipe, measured: Sequence[Series], mode: str
) -> list[Series]:
    """Marker-only traces of the equilibrium's prediction for each measured trace.

    The waveform stays the primary signal; the reconstruction is drawn as a
    marker at every slice that holds a finite value, in the same canonical
    unit as the trace it belongs to (display scaling is applied later, to
    both alike).  ``mode="both"`` adds the measured constraint value the
    solver was given, which shows where the reconstruction's input differs
    from the waveform itself -- a per-channel family only: a scalar family's
    constraint (plasma current, diamagnetic flux) *is* the drawn waveform
    sampled at the slices, and drawing it again as a second quantity says
    nothing the waveform does not.
    """
    family, per_channel = SYNTHETIC_CONSTRAINTS[name]
    container = _container_of(recipe.y_path, "{i}") if per_channel else ""
    identifiers = (
        _channel_identifiers(ods, container, _count(ods, container)) if per_channel else []
    )
    leaves = (("reconstructed", "reconstruction", "o"),)
    if mode == "both" and per_channel:
        leaves += (("measured", "constraint", "x"),)
    indexed = {leaf: _constraint_index(ods, family, per_channel, leaf) for leaf, _, _ in leaves}
    extra: list[Series] = []
    for trace in measured:
        source = None
        if per_channel:
            # The trace knows its own channel index; the constraint that
            # predicts it is the one whose source names that channel.
            if trace.index is None or trace.index >= len(identifiers):
                continue
            source = identifiers[trace.index]
            if not source:
                continue
        for leaf, role, marker in leaves:
            times, values = indexed[leaf].get(source, (np.empty(0), np.empty(0)))
            if values.size == 0:
                continue
            extra.append(
                Series(
                    x=times,
                    y=values * recipe.scale,
                    label=trace.label,
                    style={"marker": marker, "linestyle": "none"},
                    entry=trace.entry,
                    channel=trace.channel,
                    position=trace.position,
                    index=trace.index,
                    role=role,
                )
            )
    return extra


ORIENTATIONS = ("canonical", "intuitive")


def _orient(traces: tuple, orientation: str) -> tuple[tuple, bool]:
    """Apply the display sign policy (``LineRecipe.orientation``) to a set of traces.

    ``intuitive`` asks the processing layer for the dominant sign of the
    measured traces (:func:`vaft.process.signal_processing.
    infer_signal_orientation`) and multiplies every trace -- measured and
    synthetic alike, so they stay comparable -- by that one ``+1``/``-1``.
    Unresolved falls back to canonical.  Returns the traces and whether a
    flip happened; nothing here touches the data object.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {', '.join(ORIENTATIONS)}; got {orientation!r}")
    if orientation == "canonical" or not traces:
        return traces, False
    from vaft.process.signal_processing import infer_signal_orientation

    # One multiplier per entry: a shot is oriented by its own convention, so
    # two shots of opposite polarity each come out positive.  Within an
    # entry the measured trace with the strongest dominant response decides,
    # so a weak channel cannot flip a strong one; synthetic traces follow.
    multipliers: dict[str, int] = {}
    for entry in dict.fromkeys(trace.entry for trace in traces):
        verdicts = [
            infer_signal_orientation(trace.y, mask=trace.valid_mask)
            for trace in traces if trace.entry == entry and not trace.role
        ]
        resolved = [v for v in verdicts if v.resolved]
        multipliers[entry] = max(resolved, key=lambda v: abs(v.statistic)).multiplier if resolved else 1
    if all(m > 0 for m in multipliers.values()):
        return traces, False
    oriented = []
    for trace in traces:
        if multipliers.get(trace.entry, 1) > 0:
            oriented.append(trace)
            continue
        yerr = trace.yerr
        if yerr is not None and np.ndim(yerr) == 2:
            # Lower and upper distances change places with the sign.
            yerr = np.asarray(yerr)[::-1]
        oriented.append(dataclasses.replace(trace, y=np.asarray(trace.y) * -1.0, yerr=yerr))
    return tuple(oriented), True


def _smooth_option(options: Mapping[str, Any], abscissa: Abscissa) -> float | None:
    """``smooth=``: a rolling-median window in seconds, validated, or ``None``.

    The window is a duration, so it only means something on a time abscissa;
    a non-positive, non-finite or non-numeric value is refused rather than
    silently drawing the raw trace.
    """
    value = options.get("smooth")
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"smooth= is a rolling-median window in seconds; got {value!r}")
    window = float(value)
    if not np.isfinite(window) or window <= 0.0:
        raise ValueError(f"smooth= must be a finite, positive window in seconds; got {value!r}")
    if abscissa.name != "time":
        raise ValueError(
            f"smooth= is a window in seconds and needs the time abscissa; got x={abscissa.name!r}"
        )
    return window


def _smooth_note(window: float) -> str:
    """How a smoothed figure says so: ``(median 0.5 ms)``."""
    return f"(median {window * 1e3:g} ms)"


def _rolling_median(x: Any, y: Any, window: float) -> np.ndarray:
    """A centred, NaN-aware rolling median of ``y`` over ``window`` in ``x`` units.

    The window is converted to samples from the median spacing of ``x``;
    below two samples it is a no-op.  NaNs are ignored inside a window and
    stay NaN in the result, so a gap in the data (a detector out of range)
    remains a gap instead of being filled from its neighbours.
    """
    import pandas as pd

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.size < 3:
        return y.copy()
    steps = np.diff(x)
    steps = np.abs(steps[np.isfinite(steps) & (steps != 0.0)])
    if steps.size == 0:
        return y.copy()
    samples = int(round(float(window) / float(np.median(steps))))
    if samples < 2:
        return y.copy()
    samples = min(samples | 1, y.size if y.size % 2 else y.size - 1)
    smoothed = (
        pd.Series(y).rolling(samples, center=True, min_periods=1).median().to_numpy()
    )
    return np.where(np.isnan(y), np.nan, smoothed)


def _smoothed_trace(trace: Series, window: float) -> Series:
    """``trace`` with its values replaced by their rolling median."""
    return dataclasses.replace(trace, y=_rolling_median(trace.x, trace.y, window))


def _build_line_series(
    entries: Sequence[tuple[str, Any]], recipe: LineRecipe, **options: Any
) -> LineSeries:
    plot_name = options.pop("_plot_name", None)
    spec = get_spec(plot_name) if plot_name is not None else None
    subject = spec.subject if spec is not None else None
    # Inside a composite the suptitle carries subject/unit/shot, so a member
    # keeps the short recipe title that identifies it within the figure.
    panel_member = bool(options.pop("_panel_member", False))
    traces: list[Series] = []
    synthetic = _synthetic_option(options, spec.name if spec is not None else "")
    emission, line_index = _emission_options(options)
    requested = options.get("x") or "time"
    abscissa = _abscissa_of(recipe, requested, spec.name if spec is not None else None)
    if synthetic and requested != "time":
        raise ValueError(
            "the reconstruction overlay is a value per equilibrium slice, drawn against "
            f"time; it cannot be placed on the {requested!r} abscissa. Pass x='time' or "
            "drop synthetic=."
        )
    resolved: list[str] = []
    overlaid: set[int] = set()
    smooth = _smooth_option(options, abscissa)
    for entry_label, ods in entries:
        measured = _build_line_traces(
            ods,
            recipe,
            entry_label=entry_label,
            selection=_selection_option(options),
            validity=options.get("validity"),
            emission=emission,
            line_index=line_index,
            abscissa=abscissa,
            resolved=resolved,
        )
        if smooth is not None:
            measured = [_smoothed_trace(trace, smooth) for trace in measured]
        traces.extend(measured)
        if synthetic:
            overlay = _synthetic_traces(ods, spec.name, recipe, measured, synthetic)
            overlaid.update(id(trace) for trace in overlay)
            traces.extend(overlay)
    # One figure carries one abscissa: a trace this input cannot place on the
    # requested one puts every trace on the sample index, and the axis says
    # index rather than labelling one as a time.
    drawn = abscissa
    xunit = options.get("xunit")
    if any(name != abscissa.name for name in resolved):
        drawn = INDEX_ABSCISSA
        # The fallback changes what the caller asked for, so it says so: a
        # unit conversion has nothing to convert on an index, and a per-slice
        # overlay has no index of its own on the waveforms' sample axis.
        dropped = ", the reconstruction overlay is dropped" if overlaid else ""
        ignored = f", xunit={xunit!r} is ignored" if xunit else ""
        warnings.warn(
            f"{spec.name if spec is not None else recipe.title}: an entry cannot be placed "
            f"on {abscissa.name!r}; every trace is drawn on the sample index{ignored}{dropped}",
            stacklevel=2,
        )
        xunit = None
        traces = [
            dataclasses.replace(trace, x=np.arange(np.asarray(trace.y).size, dtype=float))
            for trace in traces
            if id(trace) not in overlaid
        ]
    x_display = _resolve_axis_display(
        drawn.unit or ("s" if drawn.name == "time" else ""),
        unit=xunit, subject=subject,
        series_values=[trace.x for trace in traces],
    )
    y_display = _resolve_axis_display(
        recipe.y_unit, unit=options.get("yunit"), subject=subject,
        quantity=spec.quantity if spec is not None else None,
        series_values=[trace.y for trace in traces],
    )
    scaled = tuple(
        _apply_display(trace, x_scale=x_display.scale, y_scale=y_display.scale)
        for trace in traces
    )
    scaled, flipped = _orient(scaled, options.get("orientation", recipe.orientation))
    if panel_member:
        default_title = recipe.title
    else:
        default_title = _decorated_title(recipe.title, y_display.unit, entries)
    if flipped:
        default_title = f"{default_title} — intuitive orientation (sign flipped)"
    if smooth is not None:
        default_title = f"{default_title} {_smooth_note(smooth)}"
    # ``time_range`` (seconds) is the time window a caller asks for; it was
    # accepted and then ignored by every line plot. On a time axis it sets the
    # limits, converted to the axis's display unit; an explicit ``x_limits``
    # (already in display units) still wins.  On any other abscissa -- asked
    # for with ``x=``, or the sample index the figure fell back to -- a window
    # in seconds means nothing, and it is refused rather than dropped (cold
    # review 0.8.0 delta-absorb-2 F2): the rule ``time=`` follows.
    x_limits = options.get("x_limits")
    window = _range_option(options, "time_range")
    if x_limits is None and window is not None:
        if drawn.name != "time":
            raise ValueError(
                f"time_range= windows the time axis; {plot_name or recipe.title!r} draws x={drawn.name!r} "
                f"({drawn.label}) here, which a window in seconds cannot limit"
            )
        x_limits = (float(window[0]) * x_display.scale, float(window[1]) * x_display.scale)
    model = LineSeries(
        series=scaled,
        x_label=drawn.label,
        x_unit=x_display.unit,
        y_label=recipe.y_label,
        y_unit=y_display.unit,
        title=options.get("title", default_title),
        x_limits=x_limits,
        log_y=bool(options.get("log_y", False)),
        display=y_display,
    )
    layout = options.get("layout") or "overlay"
    if panel_member and layout != "overlay":
        raise ValueError("a composite's members cannot themselves take a layout")
    if layout == "overlay":
        return model
    return _lay_out(model, layout, entries=entries, recipe=recipe, options=options,
                    suptitle=options.get("title", _decorated_title(recipe.title, y_display.unit, entries)))


from vaft.plot.display import COORDINATE_LABELS as _COORDINATE_LABELS  # noqa: E402
from vaft.plot.display import PROFILE_COORDINATES  # noqa: E402

#: Stored leaves the equilibrium coordinates are read from when a recipe
#: declares no ``coordinate_paths``.  The radial coordinates are assembled
#: from ``r_inboard``/``r_outboard`` (see :func:`_radial_arrays`) and
#: ``sqrt_phi_norm`` from ``phi``, so they have no single leaf here.
_EQUILIBRIUM_COORDINATES = {
    "rho_tor_norm": "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
    "psi_norm": "equilibrium.time_slice.{i}.profiles_1d.psi_norm",
}

#: The coordinates built from the midplane crossings of each flux surface.
_RADIAL_COORDINATES = ("r_major", "r_minor")
_FLUX_COORDINATES = ("rho_tor_norm", "psi_norm", "sqrt_phi_norm")


#: Equilibrium abscissae, weakest last. When entries in one figure resolve to
#: different coordinates they all fall back to the weakest any of them supports,
#: because a figure has one x axis and it has to describe every curve on it.
_COORDINATE_FALLBACK_ORDER = (
    "rho_tor_norm", "sqrt_phi_norm", "r_major", "r_minor", "psi_norm", "index"
)


def _coordinate_options(recipe: ProfileRecipe) -> tuple[str, ...]:
    """The coordinates ``recipe`` can be drawn against.

    A recipe that declares its own ``coordinate_paths`` (a diagnostic
    profile) offers exactly those; an equilibrium profile offers
    :data:`vaft.plot.display.PROFILE_COORDINATES`.
    """
    if recipe.coordinate_paths:
        return tuple(recipe.coordinate_paths)
    return PROFILE_COORDINATES


#: The sample index is an abscissa every line plot can offer: it needs no
#: stored axis, and it is what the builder already falls back to when the
#: recipe's own time axis is missing.
INDEX_ABSCISSA = Abscissa("index", label="Sample index")

#: Every abscissa name any recipe declares, for the option schema's static
#: vocabulary; :func:`abscissa_options_for` narrows it to one plot.
ABSCISSA_NAMES = ("time", "index", "ip")


def abscissa_options(recipe: LineRecipe) -> tuple[str, ...]:
    """The abscissae ``recipe`` offers: time, its declared siblings, the index."""
    return ("time", *(entry.name for entry in recipe.abscissae), "index")


def abscissa_options_for(name: str) -> tuple[str, ...] | None:
    """The ``x=`` vocabulary of plot ``name``, or ``None`` if it takes none."""
    recipe = RECIPES.get(name)
    if isinstance(recipe, LineRecipe):
        return abscissa_options(recipe)
    if isinstance(recipe, PanelRecipe):
        options: list[str] = []
        for member in recipe.members:
            for option in abscissa_options_for(member) or ():
                if option not in options:
                    options.append(option)
        return tuple(options) or None
    return None


def _abscissa_of(recipe: LineRecipe, name: str, plot_name: str | None = None) -> Abscissa:
    """The declaration behind ``x=name``, or a ``ValueError`` naming the options."""
    if name == "time":
        return Abscissa("time", recipe.x_paths, recipe.x_label, recipe.x_unit)
    if name == "index":
        return INDEX_ABSCISSA
    for entry in recipe.abscissae:
        if entry.name == name:
            return entry
    options = abscissa_options(recipe)
    raise ValueError(
        f"{plot_name or recipe.title} takes x= one of {', '.join(options)}; got {name!r}"
    )


def coordinate_options_for(name: str) -> tuple[str, ...] | None:
    """The ``coordinate=`` vocabulary of plot ``name``, or ``None`` if it takes none.

    A 1-D profile offers :func:`_coordinate_options`; a spatial plot its own
    ``coordinates``; the option validator asks here so the
    schema's global vocabulary never refuses a name a recipe accepts.
    """
    recipe = RECIPES.get(name)
    if isinstance(recipe, CallableRecipe):
        return recipe.coordinates.options if recipe.coordinates is not None else None
    if isinstance(recipe, ProfileRecipe):
        return _coordinate_options(recipe)
    if isinstance(recipe, ChannelProfileRecipe):
        return tuple(recipe.coordinates)
    if isinstance(recipe, PanelRecipe):
        options: list[str] = []
        for member in recipe.members:
            for option in coordinate_options_for(member) or ():
                if option not in options:
                    options.append(option)
        return tuple(options) or None
    return None


def coordinate_default_for(name: str) -> Any:
    """The ``coordinate=`` plot ``name`` applies when none is passed, or ``None``."""
    recipe = RECIPES.get(name)
    if isinstance(recipe, CallableRecipe):
        return recipe.coordinates.default if recipe.coordinates is not None else None
    if isinstance(recipe, (ProfileRecipe, ChannelProfileRecipe)):
        return recipe.default_coordinate
    return None


def choice_options_for(name: str, option: str) -> tuple[Any, ...] | None:
    """The vocabulary computed view ``name`` declares for choice ``option``, or ``None``."""
    recipe = RECIPES.get(name)
    if isinstance(recipe, CallableRecipe) and option in recipe.choices:
        return recipe.choices[option].options
    return None


def _check_coordinate(recipe: ProfileRecipe, coordinate: str, plot_name: str | None) -> None:
    options = _coordinate_options(recipe)
    if coordinate not in options:
        name = plot_name or recipe.y_label or recipe.y_path
        raise ValueError(
            f"{name} takes coordinate= one of {', '.join(options)}; got {coordinate!r}"
        )


def _common_coordinate(resolved: list[str], requested: str) -> str:
    """The one coordinate a figure can label, given what each entry resolved to."""
    if not resolved:
        return requested
    distinct = set(resolved)
    if len(distinct) == 1:
        return resolved[0]
    for name in reversed(_COORDINATE_FALLBACK_ORDER):
        if name in distinct:
            return name
    return "index"


def _profile_coordinate(recipe: ProfileRecipe, name: str) -> str | None:
    if recipe.coordinate_paths:
        return recipe.coordinate_paths.get(name)
    return _EQUILIBRIUM_COORDINATES.get(name)


#: The forms :attr:`ProfileRecipe.coordinate_forms` may name.
COORDINATE_FORMS = ("stored", "square")


def _declared_coordinate_form(recipe: ProfileRecipe, name: str, values: Any) -> Any:
    """``values`` of the declared leaf of ``name`` turned into ``name`` itself."""
    form = recipe.coordinate_forms.get(name, "stored")
    if form not in COORDINATE_FORMS:
        raise ValueError(f"coordinate form must be one of {', '.join(COORDINATE_FORMS)}; got {form!r}")
    if values is None or form == "stored":
        return values
    return np.square(np.asarray(values, dtype=float))


def _radial_coordinates_for(ods: Any, index: int, cache: dict | None = None) -> Any:
    """A private copy of the equilibrium with slice ``index``'s midplane radii.

    ``vaft.omas.update_equilibrium_profiles_1d_radial_coordinates`` writes
    ``profiles_1d.r_inboard``/``r_outboard`` from the 2-D flux map; it runs
    on an isolated copy so the caller's ODS is left as it was, and ``None``
    comes back for a slice it cannot serve (no boundary outline, no map).
    ``cache`` -- one per build call -- keeps a figure with several entries
    from copying the same equilibrium more than once.
    """
    key = (id(ods), int(index))
    if cache is not None and key in cache:
        return cache[key]
    try:
        from vaft.omas import update_equilibrium_profiles_1d_radial_coordinates

        private = _isolated_copy(ods, ("equilibrium",))
        update_equilibrium_profiles_1d_radial_coordinates(private, time_slice=index)
        base = f"equilibrium.time_slice.{index}.profiles_1d"
        if _array(private, f"{base}.r_inboard") is None or _array(private, f"{base}.r_outboard") is None:
            private = None
    except Exception:  # noqa: BLE001 - an underivable slice falls back, it does not fail
        private = None
    if cache is not None:
        cache[key] = private
    return private


def _radial_arrays(
    ods: Any, time_slice: int, size: int, cache: dict | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(r_inboard, r_outboard)`` of one slice, stored else derived privately."""
    base = f"equilibrium.time_slice.{time_slice}.profiles_1d"
    for source in (ods, None):
        if source is None:
            source = _radial_coordinates_for(ods, time_slice, cache)
            if source is None:
                return None
        inboard = _array(source, f"{base}.r_inboard")
        outboard = _array(source, f"{base}.r_outboard")
        if (
            inboard is not None and outboard is not None
            and inboard.size == size and outboard.size == size
            and np.all(np.isfinite(inboard)) and np.all(np.isfinite(outboard))
        ):
            return inboard, outboard
    return None


def _equilibrium_coordinate_values(
    ods: Any, recipe: ProfileRecipe, coordinate: str, time_slice: int, size: int,
    cache: dict | None = None,
) -> tuple[Any, str]:
    """The abscissa for one equilibrium profile, and the coordinate it really is.

    Two ways the x-axis could misstate what it shows, both guarded here:

    * the stored ``rho_tor_norm`` in files written by older mappers is
      ``sqrt(psi_N)`` -- a *poloidal* coordinate under a toroidal label, up to
      0.126 away from the real one on the packaged samples. It is detected and
      refused here rather than plotted, and the toroidal coordinate is derived
      from ``q`` on the spot when the slice can support one;
    * a missing or length-mismatched coordinate must not fall back to
      ``linspace(0, 1, n)`` under a "Normalized Toroidal Flux" label, which
      would draw a bare sample index as rho_N.

    Returns ``(values, coordinate_name)``. ``values`` is ``None`` only when
    nothing can be resolved; the name is what the axis must be labelled with,
    which is not always what was asked for.
    """
    path = _profile_coordinate(recipe, coordinate)
    values = _array(ods, path.format(i=time_slice)) if path else None
    if values is not None and values.size != size:
        values = None

    base = f"equilibrium.time_slice.{time_slice}.profiles_1d"
    psi = _array(ods, f"{base}.psi")
    psi_norm = None
    if psi is not None and psi.size == size and psi[-1] != psi[0]:
        psi_norm = (psi - psi[0]) / (psi[-1] - psi[0])

    if coordinate == "psi_norm" and values is None:
        # psi_norm is a ratio of a leaf that is always there, so a slice can
        # supply it whether or not the DD leaf itself was written.
        return psi_norm, coordinate

    if coordinate == "sqrt_phi_norm":
        # The stored toroidal flux when there is one; else integrated from q.
        # Either way sqrt(|phi|/|phi_edge|), which is rho_tor_norm's own
        # definition -- the name says where the number came from.
        phi = _array(ods, f"{base}.phi")
        if phi is not None and (phi.size != size or not np.all(np.isfinite(phi)) or not _monotone_flux(phi)):
            # A stored phi that reverses sign or turns back is no coordinate;
            # the derived one is held to the same rule (vaft.data._derived).
            phi = None
        if phi is None:
            if psi is not None:
                from vaft.data._derived import rho_tor_profile

                q = _array(ods, f"{base}.q")
                derived = rho_tor_profile(q, psi) if q is not None else None
                if derived is not None and derived.phi.size == size:
                    phi = np.asarray(derived.phi, dtype=float)
        if phi is not None and phi[-1] != 0:
            return np.sqrt(np.abs(phi) / np.abs(phi[-1])), coordinate
        if psi_norm is not None:
            return psi_norm, "psi_norm"
        return None, coordinate

    if coordinate == "r_minor":
        radial = _radial_arrays(ods, time_slice, size, cache)
        if radial is not None:
            inboard, outboard = radial
            return (outboard - inboard) / 2.0, coordinate
        if psi_norm is not None:
            return psi_norm, "psi_norm"
        return None, coordinate

    if coordinate == "rho_tor_norm":
        from vaft.data._derived import is_rho_pol_proxy, rho_tor_profile

        if values is not None and is_rho_pol_proxy(values, psi_norm):
            values = None  # the sqrt(psi_N) proxy: derive or fall back instead
        if values is None and psi is not None:
            q = _array(ods, f"{base}.q")
            derived = rho_tor_profile(q, psi) if q is not None else None
            if derived is not None and derived.rho_tor_norm.size == size:
                return derived.rho_tor_norm, coordinate
        if values is None:
            # Say psi_norm on the axis rather than draw a poloidal coordinate,
            # or a sample index, under a toroidal label.
            if psi_norm is not None:
                return psi_norm, "psi_norm"
            return None, coordinate

    return values, coordinate


def _monotone_flux(phi: np.ndarray) -> bool:
    """Whether ``phi`` runs one way from the axis without crossing zero."""
    if phi.size < 2 or phi[-1] == 0:
        return False
    fraction = phi / phi[-1]
    return bool(np.all(fraction >= -1e-12) and np.all(np.diff(fraction) >= -1e-10))


def _mirror(values: Any) -> Any:
    """``values`` reflected through its first sample, for an inboard->outboard axis."""
    if values is None:
        return None
    array = np.asarray(values)
    return np.concatenate([array[..., ::-1], array], axis=-1)


def _equilibrium_trace(
    ods: Any,
    entry_label: str,
    recipe: ProfileRecipe,
    coordinate: str,
    time_slice: int,
    cache: dict | None = None,
) -> tuple[Series | None, str]:
    """One slice-indexed profile as a trace, and the coordinate it really is.

    ``r_major`` is the one coordinate with two samples per flux surface: the
    inboard crossings run from the edge to the axis and the outboard ones
    back out, so the profile is mirrored through the axis (2n points).  A
    coordinate the slice cannot supply degrades openly:
    the axis is relabelled with what was drawn, never with what was asked.
    """
    y = _array(ods, recipe.y_path.format(i=time_slice))
    for fallback in recipe.fallback_y_paths:
        if y is None:
            y = _array(ods, fallback.format(i=time_slice))
    if y is None:
        return None, coordinate
    code, mask = _validity_of(ods, recipe.y_path, time_slice)
    spread = _uncertainty_of(ods, recipe.y_path, time_slice, y.size)
    if recipe.coordinate_paths:
        coordinate_path = _profile_coordinate(recipe, coordinate)
        x = _array(ods, coordinate_path.format(i=time_slice)) if coordinate_path else None
        if x is not None and x.size != y.size:
            x = None
        x = _declared_coordinate_form(recipe, coordinate, x)
        if x is None and coordinate == "psi_norm" and recipe.slice_container == "core_profiles.profiles_1d":
            x = _core_profile_psi_norm(ods, time_slice, y.size)
        resolved = coordinate
    elif coordinate == "r_major":
        radial = _radial_arrays(ods, time_slice, y.size, cache)
        if radial is not None:
            inboard, outboard = radial
            x = np.concatenate([inboard[::-1], outboard])
            y, spread, mask = _mirror(y), _mirror(spread), _mirror(mask)
            resolved = coordinate
        else:
            x, resolved = _equilibrium_coordinate_values(ods, recipe, "psi_norm", time_slice, y.size, cache)
    else:
        x, resolved = _equilibrium_coordinate_values(ods, recipe, coordinate, time_slice, y.size, cache)
    if x is None:
        # A sample index is not a coordinate; label it as one, do not
        # pass it off as the coordinate that was asked for.
        x = np.arange(y.size, dtype=float)
        resolved = "index"
    return (
        Series(x=x, y=y, label=entry_label, yerr=spread, validity=code, valid_mask=mask, entry=entry_label),
        resolved,
    )


def _rebuild_against(
    trace_entries: Sequence[tuple[str, Any]],
    traces: Sequence[Series],
    resolved: Sequence[str],
    recipe: ProfileRecipe,
    wanted: str,
    time_slice: int,
    cache: dict | None,
) -> list[Series] | None:
    """Every trace against ``wanted``, or ``None`` when one entry cannot supply it."""
    rebuilt: list[Series] = []
    for (entry_label, ods), trace, was in zip(trace_entries, traces, resolved):
        if was == wanted:
            rebuilt.append(trace)
            continue
        redrawn, got = _equilibrium_trace(ods, entry_label, recipe, wanted, time_slice, cache)
        if redrawn is None or got != wanted:
            return None
        rebuilt.append(redrawn)
    return rebuilt


def _wall_midplane_radii(ods: Any, z0: float | None) -> tuple[list[float], str]:
    """The wall's crossings of the horizontal line ``Z = z0``, with its label.

    An ``r_major`` axis is the midplane radius, so the limiter marks belong
    where the limiter outline crosses the axis height, not at the outline's
    extreme radii (the same on a circular limiter, different on a shaped
    one).  A description without a crossing at that height, or a vessel
    description, falls back to the extremes :func:`_wall_radii` reports.
    """
    radii, surface = _wall_radii(ods)
    if z0 is None or not np.isfinite(z0) or surface != "Limiter":
        return radii, surface
    crossings: list[float] = []
    for layer in _wall_layers(ods):
        r = np.asarray(layer.r, dtype=float).ravel()
        z = np.asarray(layer.z, dtype=float).ravel()
        if r.size < 2:
            continue
        for a, b in zip(range(r.size), list(range(1, r.size)) + [0]):
            za, zb = z[a] - z0, z[b] - z0
            if za == zb:
                continue
            if (za <= 0.0 < zb) or (zb <= 0.0 < za):
                crossings.append(float(r[a] + (r[b] - r[a]) * (-za) / (zb - za)))
    return (crossings, surface) if len(crossings) >= 2 else (radii, surface)


def _profile_reference_lines(ods: Any, time_slice: int, coordinate: str, traces: Sequence[Series]) -> tuple[ReferenceLine, ...]:
    """The markers a geometric abscissa deserves: the axis and the limiter.

    ``r_major``: the magnetic axis and the wall's two crossings of the axis
    height (one legend entry; the surface is the limiter or the vessel as
    ``_wall_radii`` says), read from the first entry: one axis, one wall per
    figure.  ``r_minor``: the last closed flux surface, the widest edge over
    the entries drawn.  Flux coordinates carry none.
    """
    lines: list[ReferenceLine] = []
    if coordinate == "r_major":
        base = f"equilibrium.time_slice.{time_slice}.global_quantities.magnetic_axis"
        axis_r = _finite_scalar(_get(ods, f"{base}.r"))
        axis_z = _finite_scalar(_get(ods, f"{base}.z"))
        if axis_r is not None:
            lines.append(ReferenceLine(axis_r, "Magnetic axis", {"color": "feature:axis", "linestyle": "--"}))
        radii, surface = _wall_midplane_radii(ods, axis_z)
        if radii:
            lines.append(ReferenceLine(min(radii), surface))
            lines.append(ReferenceLine(max(radii), ""))
    elif coordinate == "r_minor" and traces:
        edge = max(float(np.asarray(trace.x)[-1]) for trace in traces if np.asarray(trace.x).size)
        lines.append(ReferenceLine(edge, "LCFS", {"color": "feature:boundary"}))
    return tuple(lines)


# --- rational surfaces -----------------------------------------------------

#: The options that ask a view to mark rational surfaces: ``rational_q=`` (a
#: q value or several) and ``resonances=`` (``(m, n)`` harmonics).  Both are
#: declared-only (:data:`vaft.plot.backend.options.DECLARED_ONLY_OPTIONS`):
#: only the plots in :data:`RATIONAL_SURFACE_PLOTS` take them.
RATIONAL_SURFACE_OPTIONS = ("rational_q", "resonances")

#: The 2-D equilibrium maps (contours ``psi_N(R, Z) = root``) and the 1-D
#: profiles (vertical markers on a flux abscissa) that draw rational surfaces.
RATIONAL_SURFACE_PLOTS = frozenset({
    "equilibrium_field_psi",
    "equilibrium_field_2d",
    "equilibrium_profile_pressure",
    "equilibrium_profile_q",
    "equilibrium_profile_j_tor",
    "equilibrium_profile_pprime",
    "equilibrium_profile_f",
    "equilibrium_profile_ffprime",
    "electron_temperature_profile",
    "electron_density_profile",
})


def rational_surface_reads(name: str) -> tuple[str, ...]:
    """The DD inputs the rational-surface overlay of plot ``name`` reads.

    Beyond the base view's own: the q profile and its flux grid, the psi
    range that normalises it, the toroidal coordinate a ``rho_tor_norm``
    root is read from (stored, else integrated from q through phi), and per
    family the boundary and axis that keep a 2-D contour inside the plasma,
    or the core-profile time that picks the equilibrium slice.
    """
    base = "equilibrium.time_slice.{i}"
    reads = [
        f"{base}.time",
        f"{base}.profiles_1d.q",
        f"{base}.profiles_1d.psi",
        f"{base}.profiles_1d.psi_norm",
        f"{base}.profiles_1d.rho_tor_norm",
        f"{base}.profiles_1d.phi",
        f"{base}.global_quantities.psi_axis",
        f"{base}.global_quantities.psi_boundary",
    ]
    recipe = RECIPES.get(name)
    if isinstance(recipe, FieldRecipe):
        reads += [
            f"{base}.profiles_2d.0.grid.dim1",
            f"{base}.profiles_2d.0.grid.dim2",
            f"{base}.profiles_2d.0.psi",
            f"{base}.boundary.outline.r",
            f"{base}.boundary.outline.z",
            f"{base}.global_quantities.magnetic_axis.r",
            f"{base}.global_quantities.magnetic_axis.z",
        ]
    if isinstance(recipe, ProfileRecipe) and recipe.slice_container == "core_profiles.profiles_1d":
        reads += ["core_profiles.profiles_1d.{i}.time", "core_profiles.time"]
    return tuple(reads)


#: Camera image plots whose builder takes an explicit colour range (#2533).
CAMERA_COLOUR_LIMIT_PLOTS = frozenset({
    "camera_visible_image", "camera_visible_image_frame", "camera_visible_image_efit_overlay",
    "camera_visible_image_field_line", "camera_visible_image_vacuum_field_line",
    "camera_visible_image_fluctuation", "camera_visible_animation_frames",
})
CAMERA_COLOUR_LIMIT_OPTIONS = ("vmin", "vmax")


def declares_option(name: str, option: str) -> bool:
    """Whether plot ``name`` declares the declared-only ``option``."""
    if option == "filedb_root":
        return name in {"nbi_time_scope", "nbi_time_daq"}
    if option in RATIONAL_SURFACE_OPTIONS:
        return name in RATIONAL_SURFACE_PLOTS
    if option in MODE_OVERLAY_OPTIONS:
        return name in MODE_OVERLAY_PLOTS
    if option == "time_tolerance":
        return name.startswith("turbulent_transport_")
    if option in ("comparison_intent", "controlled_differences"):
        return name.startswith("gyrokinetics_")
    if option == "include_unconverged":
        return name in UNCONVERGED_MODE_PLOTS
    if option in VACUUM_BENCHMARK_OPTIONS:
        return name in VACUUM_BENCHMARK_PLOTS
    if option in KINETIC_STATE_OPTIONS:
        return name in KINETIC_STATE_PLOTS
    if option in SEPARATRIX_BALANCE_OPTIONS:
        return name in SEPARATRIX_BALANCE_PLOTS
    if option in CAMERA_COLOUR_LIMIT_OPTIONS:
        return name in CAMERA_COLOUR_LIMIT_PLOTS
    if sequence_declaration_for(name, option) is not None:
        return True
    return choice_options_for(name, option) is not None


def sequence_declaration_for(name: str, option: str | None = None) -> "SequenceDeclaration | None":
    """The categorical sequence plot ``name`` declares (for ``option``, when given), or ``None``."""
    recipe = RECIPES.get(name)
    declared = recipe.sequence if isinstance(recipe, CallableRecipe) else None
    if declared is None or (option is not None and declared.option != option):
        return None
    return declared


def _rational_request(options: Mapping[str, Any]) -> tuple[tuple[float, ...], tuple[tuple[int, int], ...]] | None:
    """``(q_targets, resonances)`` asked of a view, or ``None`` when neither was."""
    raw_q, raw_res = options.get("rational_q"), options.get("resonances")
    if raw_q is None and raw_res is None:
        return None
    q_targets: tuple[float, ...] = ()
    if raw_q is not None:
        if isinstance(raw_q, (str, bytes)):
            raise ValueError(f"rational_q= takes q values, not {raw_q!r}")
        try:
            q_targets = tuple(float(v) for v in np.atleast_1d(np.asarray(raw_q, dtype=float)).ravel())
        except (TypeError, ValueError):
            raise ValueError(f"rational_q= takes a q value or several; got {raw_q!r}") from None
    resonances: tuple[tuple[int, int], ...] = ()
    if raw_res is not None:
        pairs = list(raw_res) if not isinstance(raw_res, (str, bytes)) else [raw_res]
        if len(pairs) == 2 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in pairs):
            pairs = [tuple(pairs)]  # one (m, n) passed bare
        resonances = tuple(tuple(pair) if not isinstance(pair, (str, bytes)) else pair for pair in pairs)
    if not q_targets and not resonances:
        raise ValueError("rational_q= and resonances= are empty: name a q value or an (m, n) harmonic")
    return q_targets, resonances


def _warn_at_caller(message: str) -> None:
    """A ``UserWarning`` attributed to the first frame outside the vaft package.

    ``warnings.warn(skip_file_prefixes=...)`` does this from Python 3.12; the
    package supports 3.10, so the frames are counted here instead.
    """
    import os
    import sys

    package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + os.sep
    frame, level = sys._getframe(0), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, UserWarning, stacklevel=level)


def _label_digits(surfaces: Sequence[Any]) -> int:
    """Significant digits that tell every requested ``q_target`` apart (6 at least)."""
    values = [surface.q_target for surface in surfaces]
    for digits in range(6, 18):
        if len({f"{value:.{digits}g}" for value in values}) == len(values):
            return digits
    return 17


def _rational_label(surface: Any, digits: int = 6) -> str:
    """``q = 2`` for a plain value, ``2/1, 4/2 (q = 2)`` for harmonics."""
    value = f"q = {surface.q_target:.{digits}g}"
    if surface.harmonics:
        return f"{', '.join(f'{m}/{n}' for m, n in surface.harmonics)} ({value})"
    return value


def _resolve_rational_surfaces(
    ods: Any,
    time_slice: int,
    request: tuple[tuple[float, ...], tuple[tuple[int, int], ...]],
    *,
    psi_norm: Any = None,
    psi_norm_reference: str = "",
    rho_tor_norm: Any = None,
) -> tuple[tuple[Any, ...], str]:
    """The rational surfaces of one equilibrium slice, through the one resolver.

    Every overlay comes through here, and the location itself through
    :func:`vaft.process.equilibrium.rational_surfaces`; no view searches ``q``.
    ``psi_norm`` defaults to the 2-D map's normalisation (global
    ``psi_axis``/``psi_boundary``, else the profile's ends) and
    ``rho_tor_norm`` to the slice's authentic toroidal radius
    (:func:`_rho_tor_of_psi_norm`), left unavailable when the slice has none.
    A profile view passes its own abscissa instead, so a marker lands where
    its curve is drawn, and names its normalisation in
    ``psi_norm_reference``.  Returns ``(surfaces, psi_norm_reference)``, the
    latter ``"global"`` (``psi_axis``/``psi_boundary``), ``"profile_ends"`` or
    ``"stored_psi_norm"``.  An absent surface warns and is returned as absent;
    a slice that cannot be resolved raises ``ValueError``.
    """
    from vaft.process.equilibrium import rational_surfaces

    base = f"equilibrium.time_slice.{time_slice}.profiles_1d"
    q = _array(ods, f"{base}.q")
    psi = _array(ods, f"{base}.psi")
    if q is None or psi is None or q.size != psi.size or q.size < 2:
        raise ValueError(
            f"rational_q=/resonances= need {base}.q and {base}.psi on one grid; "
            f"equilibrium slice {time_slice} of this input has not got them"
        )
    if psi_norm is None:
        span = _psi_axis_boundary(ods, time_slice)
        if span is None:
            raise ValueError(
                f"rational_q=/resonances= need the psi range of equilibrium slice {time_slice} "
                "(global psi_axis/psi_boundary or profiles_1d.psi)"
            )
        psi_norm = (psi - span[0]) / (span[1] - span[0])
        stored = [
            _finite_scalar(_get(ods, f"equilibrium.time_slice.{time_slice}.global_quantities.{leaf}"))
            for leaf in ("psi_axis", "psi_boundary")
        ]
        psi_norm_reference = "global" if None not in stored else "profile_ends"
    if rho_tor_norm is None:
        try:
            rho_tor_norm = _rho_tor_of_psi_norm(ods, time_slice)[1]
        except ValueError:
            rho_tor_norm = None
    surfaces = rational_surfaces(
        psi_norm, q, q_targets=request[0], resonances=request[1], rho_tor_norm=rho_tor_norm,
    )
    span = np.abs(q[np.isfinite(q)])
    instant = _finite_scalar(_get(ods, f"equilibrium.time_slice.{time_slice}.time"))
    when = f" (t = {instant * 1e3:.2f} ms)" if instant is not None else ""
    digits = _label_digits(surfaces)
    for surface in surfaces:
        if not surface.present:
            _warn_at_caller(
                f"{_rational_label(surface, digits)} does not occur in equilibrium slice {time_slice}{when}: "
                f"|q| spans [{span.min():.3g}, {span.max():.3g}]; no surface is drawn for it"
            )
    return surfaces, psi_norm_reference or "profile_ends"


def _rational_metadata(
    surfaces: Sequence[Any], ods: Any, time_slice: int, coordinate: str,
    psi_norm_reference: str, **extra: Any
) -> dict[str, Any]:
    """The resolved surfaces as plain values, for ``extract_*`` and ``to_xarray``.

    ``psi_norm_reference`` says which psi range normalised the roots'
    ``psi_norm``: a 2-D map uses the global ``psi_axis``/``psi_boundary`` its
    contours are drawn in, a profile the abscissa it draws (the profile's ends
    or a stored ``psi_norm``), so each overlay matches its own view.
    """
    instant = _finite_scalar(_get(ods, f"equilibrium.time_slice.{time_slice}.time"))
    digits = _label_digits(surfaces)
    return {
        "equilibrium_time_slice": int(time_slice),
        "equilibrium_time": instant,
        "coordinate": coordinate,
        "psi_norm_reference": psi_norm_reference,
        **extra,
        "surfaces": [
            {
                "label": _rational_label(surface, digits),
                "q_target": surface.q_target,
                "harmonics": [list(pair) for pair in surface.harmonics],
                "requested_q": surface.requested_q,
                "status": surface.status,
                "method": surface.method,
                "roots": [
                    {
                        "root_index": root.root_index,
                        "psi_norm": root.psi_norm,
                        "rho_pol_norm": root.rho_pol_norm,
                        "rho_tor_norm": root.rho_tor_norm,
                    }
                    for root in surface.roots
                ],
            }
            for surface in surfaces
        ],
    }


def _rational_contour_layers(
    ods: Any, recipe: FieldRecipe, time_slice: int, surfaces: Sequence[Any]
) -> list[GeometryLayer]:
    """``psi_N(R, Z) = root`` for every root, one legend entry per q value.

    The map's own normalisation (global ``psi_axis``/``psi_boundary``, else the
    profile's ends) on the stored psi grid, contoured without pyplot.  Where
    the same psi_N recurs outside the plasma (beside the coils) the pieces
    outside the stored boundary are dropped; with no boundary, a piece that
    does not enclose the magnetic axis is.
    """
    import contourpy
    from matplotlib.path import Path

    r = _array(ods, recipe.r_path.format(i=time_slice))
    z = _array(ods, recipe.z_path.format(i=time_slice))
    psi = _array(ods, recipe.value_path.format(i=time_slice))
    span = _psi_axis_boundary(ods, time_slice)
    if r is None or z is None or psi is None or span is None:
        return []
    values = psi.T if recipe.values_order == "rz" or psi.shape != (z.size, r.size) else psi
    normalized = (np.asarray(values, dtype=float) - span[0]) / (span[1] - span[0])
    generator = contourpy.contour_generator(x=r, y=z, z=np.ma.masked_invalid(normalized))

    outline = None
    if recipe.boundary_paths:
        boundary_r = _array(ods, recipe.boundary_paths[0].format(i=time_slice))
        boundary_z = _array(ods, recipe.boundary_paths[1].format(i=time_slice))
        if boundary_r is not None and boundary_z is not None and boundary_r.size >= 3:
            outline = Path(np.column_stack([boundary_r, boundary_z]))
    axis_base = f"equilibrium.time_slice.{time_slice}.global_quantities.magnetic_axis"
    axis_r = _finite_scalar(_get(ods, f"{axis_base}.r"))
    axis_z = _finite_scalar(_get(ods, f"{axis_base}.z"))

    def belongs(piece: np.ndarray) -> bool:
        if outline is not None:
            # A surface just inside the edge runs along the outline; most of
            # it, not all, has to fall inside.
            return bool(np.mean(outline.contains_points(piece, radius=1e-9)) >= 0.5)
        if axis_r is not None and axis_z is not None and piece.shape[0] >= 3:
            return bool(Path(piece).contains_point((axis_r, axis_z)))
        return True

    layers: list[GeometryLayer] = []
    digits = _label_digits(surfaces)
    for colour, surface in enumerate(surfaces):
        label = _rational_label(surface, digits)
        for root in surface.roots:
            pieces = [np.asarray(p, dtype=float) for p in generator.lines(root.psi_norm)]
            pieces = [p for p in pieces if p.shape[0] >= 2 and belongs(p)]
            if not pieces:
                continue
            joined = np.concatenate(
                [np.vstack([p, [[np.nan, np.nan]]]) for p in pieces[:-1]] + [pieces[-1]]
            )
            layers.append(GeometryLayer(
                r=joined[:, 0], z=joined[:, 1], kind="polyline", label=label,
                style={"color": palette(colour), "linestyle": "--", "linewidth": 1.2},
                role=EQUILIBRIUM_ROLE,
            ))
            label = ""  # one legend entry per q value, however many roots
    return layers


def _with_rational_contours(field: Field2D, ods: Any, recipe: FieldRecipe, options: Mapping[str, Any]) -> Field2D:
    """``field`` with the requested rational surfaces drawn over it (unchanged if none)."""
    request = _rational_request(options)
    if request is None:
        return field
    time_slice = options.get("time_slice", 0)
    try:
        surfaces, reference = _resolve_rational_surfaces(ods, time_slice, request)
    except ValueError as exc:
        # A failed or degenerate slice has no surfaces to draw; the map is
        # still worth drawing, so the overlay is dropped and the reason said.
        _warn_at_caller(f"rational surfaces are not drawn on equilibrium slice {time_slice}: {exc}")
        return field
    layers = _rational_contour_layers(ods, recipe, time_slice, surfaces)
    metadata = dict(field.metadata)
    metadata["rational_surfaces"] = _rational_metadata(surfaces, ods, time_slice, "psi_norm", reference)
    return dataclasses.replace(field, overlays=tuple(field.overlays) + tuple(layers), metadata=metadata)


#: The profile abscissae a rational surface can be marked on, by the root
#: coordinate that places it.  ``sqrt_phi_norm`` is sqrt(|phi|/|phi_edge|),
#: rho_tor_norm's own definition, so it takes the toroidal root.
_RATIONAL_ROOT_COORDINATE = {
    "psi_norm": "psi_norm",
    "rho_tor_norm": "rho_tor_norm",
    "sqrt_phi_norm": "rho_tor_norm",
}


def _rational_reference_lines(
    entries: Sequence[tuple[str, Any]],
    recipe: ProfileRecipe,
    coordinate: str,
    options: Mapping[str, Any],
) -> tuple[tuple[ReferenceLine, ...], dict[str, Any]]:
    """Markers at the requested rational surfaces, on the abscissa actually drawn.

    The equilibrium slice is the view's own for an equilibrium profile, and
    the one nearest the profile's time for a core profile, whose times are
    recorded and, when they differ, stated in the legend and a warning.  An
    abscissa no root can be placed on (a midplane radius, a sample index, an
    unavailable toroidal radius) draws no marker and says why.
    """
    request = _rational_request(options)
    if request is None or not entries:
        return (), {}
    entry_label, ods = entries[0]
    if len(entries) > 1:
        _warn_at_caller(
            f"rational surfaces are marked for the first entry ({entry_label}) only; "
            "each entry has its own q profile"
        )
    root_coordinate = _RATIONAL_ROOT_COORDINATE.get(coordinate)
    if root_coordinate is None:
        _warn_at_caller(
            f"rational surfaces are not marked on a {coordinate} abscissa: a root is located "
            "in flux (psi_norm, rho_tor_norm, sqrt_phi_norm), and placing it on this axis "
            "would be a guess"
        )
        return (), {}

    time_slice = options.get("time_slice", 0)
    extra: dict[str, Any] = {}
    suffix = ""
    if recipe.slice_container == "core_profiles.profiles_1d":
        profile_time = slice_times(ods, "core_profiles.profiles_1d")
        instant = float(profile_time[time_slice]) if 0 <= time_slice < profile_time.size else np.nan
        if not np.isfinite(instant) or not _count(ods, "equilibrium.time_slice"):
            _warn_at_caller(
                f"rational surfaces are not marked: core_profiles.profiles_1d[{time_slice}] stores no "
                "time or there is no equilibrium to take q from"
            )
            return (), {}
        eq_slice = resolve_slice_option(ods, "equilibrium.time_slice", time=instant, name="rational surfaces")
        try:
            surfaces, reference = _resolve_rational_surfaces(ods, eq_slice, request)
        except ValueError as exc:
            _warn_at_caller(f"rational surfaces are not marked from equilibrium slice {eq_slice}: {exc}")
            return (), {}
        eq_time = _finite_scalar(_get(ods, f"equilibrium.time_slice.{eq_slice}.time"))
        extra = {"profile_slice": int(time_slice), "profile_time": instant}
        if eq_time is not None and abs(eq_time - instant) > 1e-9:
            suffix = f" [eq. t = {eq_time * 1e3:.2f} ms]"
            _warn_at_caller(
                f"rational surfaces come from equilibrium slice {eq_slice} (t = {eq_time:g} s), "
                f"not the profile's own time (t = {instant:g} s); the legend says so"
            )
    else:
        eq_slice = time_slice
        q = _array(ods, f"equilibrium.time_slice.{eq_slice}.profiles_1d.q")
        size = q.size if q is not None else 0
        # The view's own abscissa, so the marker sits where its curve is drawn.
        psi_view, got = _equilibrium_coordinate_values(ods, recipe, "psi_norm", eq_slice, size)
        toroidal = None
        if root_coordinate == "rho_tor_norm":
            toroidal, got_toroidal = _equilibrium_coordinate_values(ods, recipe, coordinate, eq_slice, size)
            if got_toroidal != coordinate:
                toroidal = None
        stored_psi_norm = _array(ods, f"equilibrium.time_slice.{eq_slice}.profiles_1d.psi_norm")
        view_reference = (
            "stored_psi_norm" if stored_psi_norm is not None and stored_psi_norm.size == size
            else "profile_ends"
        )
        try:
            surfaces, reference = _resolve_rational_surfaces(
                ods, eq_slice, request,
                psi_norm=psi_view if got == "psi_norm" else None,
                psi_norm_reference=view_reference if got == "psi_norm" else "",
                rho_tor_norm=toroidal,
            )
        except ValueError as exc:
            # A failed or degenerate slice: the profile is drawn, unmarked.
            _warn_at_caller(f"rational surfaces are not marked on equilibrium slice {eq_slice}: {exc}")
            return (), {}

    lines: list[ReferenceLine] = []
    unplaced: list[str] = []
    digits = _label_digits(surfaces)
    for colour, surface in enumerate(surfaces):
        label = _rational_label(surface, digits) + suffix
        for root in surface.roots:
            x = root.psi_norm if root_coordinate == "psi_norm" else root.rho_tor_norm
            if x is None:
                unplaced.append(_rational_label(surface, digits))
                continue
            lines.append(ReferenceLine(x, label, {"color": palette(colour), "linestyle": "--"}))
            label = ""
    if unplaced:
        _warn_at_caller(
            f"{', '.join(dict.fromkeys(unplaced))}: not marked on the {coordinate} axis, because "
            f"equilibrium slice {eq_slice} supplies no authentic toroidal radius"
        )
    return tuple(lines), _rational_metadata(surfaces, ods, eq_slice, coordinate, reference, **extra)


def _default_x_limits(ods: Any, coordinate: str, traces: Sequence[Series]) -> tuple[float, float] | None:
    if coordinate in _FLUX_COORDINATES:
        return (0.0, 1.0)
    if coordinate == "r_major":
        axis_z = _finite_scalar(_get(ods, "equilibrium.time_slice.0.global_quantities.magnetic_axis.z"))
        radii, _ = _wall_midplane_radii(ods, axis_z)
        return (min(radii) - 0.02, max(radii) + 0.02) if radii else None
    if coordinate == "r_minor" and traces:
        edge = max(float(np.asarray(trace.x)[-1]) for trace in traces if np.asarray(trace.x).size)
        return (0.0, 1.05 * edge) if edge > 0 else None
    return None


#: Two channels share a time base when their stamps agree to this (seconds):
#: a nanosecond, far below any VEST digitiser period.
_SHARED_AXIS_TOLERANCE = 1e-9


def channel_profile_axis(
    ods: Any, recipe: ChannelProfileRecipe, indices: Sequence[int] | None = None,
) -> np.ndarray | None:
    """The time axis every channel of ``indices`` that carries data shares, or ``None``.

    ``time_index=`` names one stored sample, and an index means the same
    instant on every channel only when they sample one grid.
    Every channel with data is checked -- never the first alone -- and any
    disagreement in length or stamps returns ``None``; ``indices=None``
    checks the whole array.  No signal preset is applied: a dead channel on
    its own axis also withdraws the slider, which is the safe direction --
    an index is then never applied to a channel off the shared grid.
    """
    container = _container_of(recipe.y_path, "{i}")
    if indices is None:
        indices = range(_count(ods, container))
    candidates = (recipe.y_path,) + tuple(recipe.fallback_y_paths)
    shared = None
    for index in indices:
        y = _first_array(ods, candidates, i=index)
        if y is None or y.size == 0:
            continue
        axis = _first_time(ods, recipe.time_paths, i=index)
        if axis is None or axis.size != y.size:
            continue
        axis = np.asarray(axis, dtype=float).ravel()
        if shared is None:
            shared = axis
        elif axis.shape != shared.shape or not np.allclose(axis, shared, rtol=0.0, atol=_SHARED_AXIS_TOLERANCE):
            return None
    return shared


def _build_channel_profile(
    entries: Sequence[tuple[str, Any]], recipe: ChannelProfileRecipe, **options: Any
) -> Any:
    """A sensor array's values at one time against position."""
    from vaft.plot.selection import classify_regions, radial_divider

    plot_name = options.pop("_plot_name", None)
    spec = get_spec(plot_name) if plot_name else None
    subject = spec.subject if spec is not None else None
    panel_member = bool(options.pop("_panel_member", False))
    if "layout" in options:
        raise ValueError(f"{plot_name or recipe.title} takes no layout=; coordinate='z' already splits the array")
    coordinate = options.get("coordinate") or recipe.default_coordinate
    if coordinate not in recipe.coordinates:
        raise ValueError(
            f"{plot_name or recipe.title} takes coordinate= one of {', '.join(recipe.coordinates)}; got {coordinate!r}"
        )
    angle = options.get("angle") or ANGLE_SOURCES[0]
    if angle not in ANGLE_SOURCES:
        raise ValueError(f"angle must be one of {', '.join(ANGLE_SOURCES)}; got {angle!r}")
    centre = options.get("centre")
    if coordinate != "theta" and (options.get("angle") is not None or centre is not None):
        raise ValueError(
            f"angle= and centre= describe the poloidal angle; pass coordinate='theta' with them "
            f"(got coordinate={coordinate!r})"
        )
    if centre is not None:
        try:
            centre = (float(centre[0]), float(centre[1]))
            if len(centre) != 2 or len(tuple(options["centre"])) != 2:
                raise ValueError
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"centre= is (r0, z0) in metres; got {options['centre']!r}") from None
        if not all(np.isfinite(centre)):
            raise ValueError(f"centre= needs finite metres; got {options['centre']!r}")
    selection = _selection_option(options)
    container = _container_of(recipe.y_path, "{i}")
    candidates = (recipe.y_path,) + tuple(recipe.fallback_y_paths)

    given = [key for key in ("time", "time_slice", "time_index") if options.get(key) is not None]
    if len(given) > 1:
        # One instant, chosen once: two selectors
        # never compete, whichever would have been read first.
        raise ValueError(
            f"{plot_name or recipe.title} takes one of time=, time_slice=, time_index=; "
            f"got {', '.join(f'{key}=' for key in given)}"
        )
    sample_index = options.get("time_index")
    if sample_index is not None:
        if isinstance(sample_index, bool) or not isinstance(sample_index, (int, np.integer)):
            raise ValueError(f"time_index= is a sample position (an int); got {sample_index!r}")
        sample_index = int(sample_index)

    points: list[dict[str, Any]] = []   # one per entry
    stamps: list[str] = []
    for entry_label, ods in entries:
        time_value: float | None = None
        if options.get("time") is not None:
            time_value = float(options["time"])
        elif options.get("time_slice") is not None:
            if not _count(ods, "equilibrium.time_slice"):
                raise ValueError(f"{plot_name or recipe.title} takes time= (seconds); time_slice= needs a stored equilibrium")
            time_value = resolve_time_slice(ods, time_slice=int(options["time_slice"]))[1]
        total = _count(ods, container)
        indices = _resolve_selection(ods, recipe.y_path, selection, fallbacks=recipe.fallback_y_paths)
        r_all, z_all = _channel_positions(ods, container, total)
        split = radial_divider(r_all)
        regions = classify_regions(r_all, split=split) if split else [UNCLASSIFIED] * total
        shared_axis = None
        if sample_index is not None:
            shared_axis = channel_profile_axis(ods, recipe, indices)
            if shared_axis is None:
                raise ValueError(
                    f"{plot_name or recipe.title}: the selected channels of {container} do not share one "
                    "time base, so time_index= names no single instant; pass time= (seconds) instead"
                )
            if not -shared_axis.size <= sample_index < shared_axis.size:
                raise ValueError(
                    f"time_index={sample_index} is outside the {shared_axis.size} stored samples "
                    f"(0-{shared_axis.size - 1}, or counted from the end as on the PF time base)"
                )
            sample_index %= shared_axis.size
        entry_points = []
        sampled: list[float] = []
        reason = ""
        for index in indices:
            y = _first_array(ods, candidates, i=index)
            if y is None or y.size == 0:
                continue
            axis = _first_time(ods, recipe.time_paths, i=index)
            if axis is None or axis.size != y.size:
                continue
            if not _channel_passes_signal_preset(ods, recipe.y_path, index, y, selection, options.get("validity")):
                continue
            if sample_index is not None:
                sample, stored, reason = sample_index, float(axis[sample_index]), f"sample {sample_index}"
            else:
                sample, stored, reason = resolve_time_sample(axis, time_value)
            sampled.append(stored)
            code, mask = _validity_of(ods, recipe.y_path, index)
            valid = True
            if mask is not None and np.asarray(mask).size == y.size:
                valid = bool(np.asarray(mask, dtype=bool)[sample])
            elif code is not None and int(np.asarray(code).ravel()[0]) != 0:
                valid = False
            entry_points.append({
                "r": float(r_all[index]), "z": float(z_all[index]), "y": float(y[sample]),
                "valid": valid, "region": regions[index], "channel": index,
                "angle_stored": _get(ods, f"{container}.{index}.poloidal_angle"),
            })
        points.append({"label": entry_label, "points": entry_points, "r": r_all, "z": z_all})
        stamps.append(_sampled_stamp(sampled, reason))

    y_display = _resolve_axis_display(
        recipe.y_unit, unit=options.get("yunit"), subject=subject,
        quantity=spec.quantity if spec is not None else None,
        series_values=[np.asarray([pt["y"] for pt in entry["points"]]) for entry in points],
    )
    # One stamp when every shot resolved to the same time; otherwise each
    # shot's own, so a title never understates a second shot's sample.
    distinct = list(dict.fromkeys(stamps))
    if len(distinct) <= 1:
        stamp_text = distinct[0] if distinct else ""
    else:
        stamp_text = "; ".join(f"{entry['label']}: {stamp}" for entry, stamp in zip(points, stamps))
    heading = recipe.title or recipe.y_label
    if panel_member:
        title = heading
    else:
        title = f"{_decorated_title(heading, y_display.unit, entries)} at {stamp_text}"

    def series_for(entry: dict, keep) -> Series | None:
        chosen = [pt for pt in entry["points"] if keep(pt)]
        if not chosen:
            return None
        if coordinate == "z":
            x = np.asarray([pt["z"] for pt in chosen], dtype=float)
        elif angle == "stored":
            stored = [pt["angle_stored"] for pt in chosen]
            if any(value is None for value in stored):
                raise ValueError(
                    f"angle='stored' needs a poloidal_angle on every selected channel of {container}; "
                    "this input stores none"
                )
            x = np.degrees(np.mod(np.asarray(stored, dtype=float), 2.0 * np.pi))
        else:
            from vaft.process.magnetics import magnetics_sensor_centre, magnetics_sensor_poloidal_angle

            origin = tuple(centre) if centre is not None else magnetics_sensor_centre(entry["r"], entry["z"])
            x = np.degrees(magnetics_sensor_poloidal_angle(
                [pt["r"] for pt in chosen], [pt["z"] for pt in chosen], origin
            ))
        order = np.argsort(x, kind="stable")
        y = np.asarray([pt["y"] for pt in chosen], dtype=float)[order] * y_display.scale
        valid = np.asarray([pt["valid"] for pt in chosen], dtype=bool)[order]
        return Series(
            x=x[order], y=y, label=entry["label"], entry=entry["label"],
            valid_mask=None if valid.all() else valid,
            style={"marker": "o", "linestyle": "-"},
        )

    def profile(series: Sequence[Series], panel_title: str, origin_text: str = "") -> Profile1D:
        if coordinate == "z":
            label = "Z [m]"
        else:
            label = (f"Poloidal angle θ [deg]{origin_text}" if angle == "geometric" else "Stored poloidal angle [deg]")
        return Profile1D(
            series=tuple(s for s in series if s is not None),
            coordinate_label=label,
            y_label=recipe.y_label,
            y_unit=y_display.unit,
            title=panel_title,
            x_limits=(0.0, 360.0) if coordinate == "theta" else None,
            display=y_display,
        )

    if coordinate == "theta":
        origin_text = ""
        if angle == "geometric" and points:
            from vaft.process.magnetics import magnetics_sensor_centre

            r0, z0 = tuple(centre) if centre is not None else magnetics_sensor_centre(points[0]["r"], points[0]["z"])
            origin_text = f" about (R, Z) = ({r0:.3f}, {z0:.3f}) m"
        return profile([series_for(entry, lambda pt: True) for entry in points], title, origin_text)

    panels: list[Profile1D] = []
    for region, panel_title in ((INBOARD, "inboard"), (OUTBOARD, "outboard"), (UNCLASSIFIED, "unclassified")):
        series = [series_for(entry, lambda pt, region=region: pt["region"] == region) for entry in points]
        if any(s is not None for s in series):
            panels.append(profile(series, panel_title))
    if not panels:
        raise ValueError(f"{plot_name or recipe.title}: no channel of {container} carries a sample to draw")
    return Panels(models=tuple(panels), ncols=len(panels), share_x=False, suptitle=title)


def _sampled_stamp(sampled: Sequence[float], reason: str) -> str:
    """The instant a spatial profile shows, without hiding a spread between channels.

    Channels on one grid sample the same stored time and the stamp names it;
    channels on their own axes each snap to their nearest sample, and the
    stamp then gives the range they span rather than the first one's time.
    """
    if not sampled:
        return "no sample"
    low, high = min(sampled), max(sampled)
    if high - low <= _SHARED_AXIS_TOLERANCE:
        return f"t = {low * 1e3:.2f} ms ({reason})"
    return f"{reason}: channels sampled {low * 1e3:.2f}-{high * 1e3:.2f} ms"


def _build_profile_1d(
    entries: Sequence[tuple[str, Any]], recipe: ProfileRecipe, **options: Any
) -> Profile1D:
    plot_name = options.pop("_plot_name", None)
    spec = get_spec(plot_name) if plot_name else None
    subject = spec.subject if spec is not None else None
    # Inside a composite the suptitle carries subject/unit/shot, so a member
    # keeps the short recipe title that identifies it within the figure.
    panel_member = bool(options.pop("_panel_member", False))
    coordinate = options.get("coordinate") or recipe.default_coordinate
    _check_coordinate(recipe, coordinate, plot_name)
    time_slice = options.get("time_slice", 0)
    cache: dict = {}
    traces: list[Series] = []
    trace_entries: list[tuple[str, Any]] = []
    resolved_per_entry: list[str] = []
    for entry_label, ods in entries:
        if recipe.index == "channel":
            selection = _selection_option(options)
            indices = _resolve_selection(ods, recipe.y_path, selection)
            x_values, y_values = [], []
            upper_errors, lower_errors = [], []
            valid_points: list[bool] = []
            coordinate_path = _profile_coordinate(recipe, coordinate)
            for index in indices:
                x = _get(ods, coordinate_path.format(i=index)) if coordinate_path else None
                y = _get(ods, recipe.y_path.format(i=index))
                if x is None or y is None:
                    continue
                y_flat = np.asarray(y, dtype=float).ravel()
                # A channel is one point of the profile; the signal presets
                # apply to it as they do to a trace (vaft.plot.selection).
                if not _channel_passes_signal_preset(
                    ods, recipe.y_path, index, y_flat, selection, options.get("validity"),
                ):
                    continue
                x_values.append(float(np.asarray(x, dtype=float).ravel()[0]))
                position = min(time_slice, y_flat.size - 1) if y_flat.size else 0
                y_values.append(float(y_flat[position]) if y_flat.size else np.nan)
                # The channel's stored uncertainty at the same sample:
                # <node>_error_upper, and _error_lower when stored beside it.
                upper, lower = (
                    _array(ods, f"{recipe.y_path}_error_{side}".format(i=index))
                    for side in ("upper", "lower")
                )
                upper_errors.append(
                    float(upper[position]) if upper is not None and upper.size == y_flat.size and y_flat.size
                    else np.nan
                )
                lower_errors.append(
                    float(lower[position]) if lower is not None and lower.size == y_flat.size and y_flat.size
                    else np.nan
                )
                # Each point carries its channel's flag at the sampled position,
                # so a stated validity= can demote or mask it: a
                # condemned channel the preset lets through is not drawn as valid.
                # The stored per-sample mask is authoritative when present; the
                # scalar is "worst state reached" and decides only without one
                # (the Series.is_invalid_channel rule).  Without validity=
                # no flag is attached: the preset has already left condemned
                # channels out, and a per-sample flag on a channel it kept must
                # not demote the point by default -- 0.7.1 drew it plainly, and
                # the contract is that an unstated validity changes nothing.
                if options.get("validity") is None:
                    code, mask = None, None
                else:
                    code, mask = _validity_of(ods, recipe.y_path, index)
                if mask is not None and np.asarray(mask).size == y_flat.size and y_flat.size:
                    valid = bool(np.asarray(mask, dtype=bool).ravel()[position])
                else:
                    valid = code is None or int(np.asarray(code).ravel()[0]) >= 0
                valid_points.append(valid)
            if x_values:
                order = np.argsort(x_values)
                flags = np.asarray(valid_points, dtype=bool)[order]
                traces.append(
                    Series(
                        x=np.asarray(x_values)[order],
                        y=np.asarray(y_values)[order],
                        label=entry_label,
                        entry=entry_label,
                        yerr=_channel_profile_spread(upper_errors, lower_errors, order),
                        valid_mask=None if flags.all() else flags,
                        style={"marker": "o", "linestyle": "-"},
                    )
                )
                trace_entries.append((entry_label, ods))
                resolved_per_entry.append(coordinate)
            continue

        trace, resolved = _equilibrium_trace(ods, entry_label, recipe, coordinate, time_slice, cache)
        if trace is None:
            continue
        traces.append(trace)
        trace_entries.append((entry_label, ods))
        resolved_per_entry.append(resolved)

    # One figure carries one abscissa. Entries can resolve to different
    # coordinates -- one slice derives rho_tor_norm, another only has psi_norm --
    # and labelling from whichever came last would put a curve on an axis that
    # does not describe it, with the label flipping on input order alone. They
    # fall back together instead, to the weakest coordinate any entry supports,
    # each entry rebuilt against it (a mirrored r_major trace cannot be patched).
    drawn_coordinate = _common_coordinate(resolved_per_entry, coordinate)
    if len(set(resolved_per_entry)) > 1 and recipe.index != "channel":
        # Every entry is rebuilt against the common coordinate; if any entry
        # cannot supply it either, all of them go to a sample index together
        # -- never one entry on a coordinate under another's label.
        rebuilt = _rebuild_against(trace_entries, traces, resolved_per_entry, recipe, drawn_coordinate, time_slice, cache)
        if rebuilt is None:
            drawn_coordinate = "index"
            rebuilt = [
                dataclasses.replace(trace, x=np.arange(np.asarray(trace.y).size, dtype=float))
                for trace in traces
            ]
        traces = rebuilt

    y_display = _resolve_axis_display(
        recipe.y_unit, unit=options.get("yunit"), subject=subject,
        quantity=spec.quantity if spec is not None else None,
        series_values=[trace.y for trace in traces],
    )
    scaled = tuple(
        _apply_display(trace, x_scale=1.0, y_scale=y_display.scale)
        for trace in traces
    )
    scaled, flipped = _orient(scaled, options.get("orientation", recipe.orientation))
    if panel_member:
        default_title = recipe.y_label
    else:
        default_title = _decorated_title(recipe.y_label, y_display.unit, entries)
    if flipped:
        default_title = f"{default_title} — intuitive orientation (sign flipped)"
    first_ods = trace_entries[0][1] if trace_entries else (entries[0][1] if entries else None)
    reference_lines: tuple[ReferenceLine, ...] = ()
    x_limits = options.get("x_limits")
    if first_ods is not None and recipe.index != "channel":
        reference_lines = _profile_reference_lines(first_ods, time_slice, drawn_coordinate, scaled)
        if x_limits is None:
            x_limits = _default_x_limits(first_ods, drawn_coordinate, scaled)
    metadata: dict[str, Any] = {}
    if recipe.index != "channel":
        rational_lines, rational = _rational_reference_lines(
            trace_entries, recipe, drawn_coordinate, options,
        )
        reference_lines = reference_lines + rational_lines
        if rational:
            metadata["rational_surfaces"] = rational
    return Profile1D(
        series=scaled,
        coordinate_label=_COORDINATE_LABELS.get(drawn_coordinate, drawn_coordinate),
        y_label=recipe.y_label,
        y_unit=y_display.unit,
        title=options.get("title", default_title),
        x_limits=x_limits,
        display=y_display,
        reference_lines=reference_lines,
        metadata=metadata,
    )


def _build_geometry_entries(
    entries: Sequence[tuple[str, Any]], recipe: GeometryRecipe, **options: Any
) -> GeometryLayers:
    """One geometry view built from every entry, not just the first.

    A single entry is drawn exactly as the recipe describes it -- same colours,
    same labels, no legend where there was none.  With several, each entry's
    layers are tagged with its label so the renderer can colour the stack by
    entry, and the recipe's own colours are dropped: keeping them would draw
    two machines in one colour, which is the bug this exists to fix.  Layer
    labels are prefixed with the entry so a composed view still says which
    part of which machine it is naming.
    """
    if len(entries) == 1:
        return _build_geometry(entries[0][1], recipe, **options)

    layers: list[GeometryLayer] = []
    title = recipe.title
    # The colour key has to separate the inputs even when they carry the same
    # label -- one shot read from two sources is a real comparison -- while the
    # legend keeps the label it was given.
    seen: dict[str, int] = {}
    for entry_label, ods in entries:
        text = str(entry_label)
        drawn = seen.get(text, 0)
        seen[text] = drawn + 1
        key = text if not drawn else f"{text}#{drawn}"
        built = _build_geometry(ods, recipe, **options)
        title = built.title
        labelled = False
        for layer in built.layers:
            style = {key: value for key, value in layer.style.items() if key != "color"}
            if layer.kind == "text":
                # An annotation is not a legend key; it keeps its own text.
                layers.append(dataclasses.replace(layer, style=style, entry=key))
                continue
            label = f"{entry_label} {layer.label}".strip() if layer.label else str(entry_label)
            if layer.label or not labelled:
                labelled = True
            else:
                # One legend key per entry for a single-layer recipe; a
                # multi-layer recipe names its parts and keeps them all.
                label = ""
            layers.append(
                dataclasses.replace(layer, style=style, label=label, entry=key)
            )
    return GeometryLayers(
        layers=tuple(layers),
        x_label=recipe.x_label,
        y_label=recipe.y_label,
        title=options.get("title", title),
    )


def _build_geometry(ods: Any, recipe: GeometryRecipe, **options: Any) -> GeometryLayers:
    time_slice = options.get("time_slice", 0)
    layers: list[GeometryLayer] = []
    for kind, r_template, z_template, container, label_template, style in recipe.layers:
        if container == "equilibrium.time_slice":
            indices = [time_slice]
        else:
            indices = list(range(_count(ods, container)))
        if kind == "points":
            r_values, z_values, placed = [], [], []
            for index in indices:
                r = _get(ods, r_template.format(i=index))
                z = _get(ods, z_template.format(i=index))
                if r is None or z is None:
                    continue
                r_values.append(float(np.asarray(r, dtype=float).ravel()[0]))
                z_values.append(float(np.asarray(z, dtype=float).ravel()[0]))
                placed.append(index)
            if r_values:
                layers.append(
                    GeometryLayer(
                        role=recipe.role,
                        r=r_values,
                        z=z_values,
                        kind="points",
                        label=label_template or recipe.title,
                        style=style,
                    )
                )
                if recipe.annotate_indices:
                    # The same channels the points loop placed, in the same order.
                    color = style.get("color", "0.3")
                    for index, r_value, z_value in zip(placed, r_values, z_values):
                        layers.append(GeometryLayer(
                            role=recipe.role,
                            r=[r_value], z=[z_value], kind="text", label=str(index),
                            style={"color": color, "fontsize": 5, "ha": "left", "va": "bottom",
                                   "xytext": (2, 1), "textcoords": "offset points"},
                        ))
            continue
        for index in indices:
            r = _array(ods, r_template.format(i=index))
            z = _array(ods, z_template.format(i=index))
            if r is None or z is None or r.size != z.size:
                continue
            layers.append(
                GeometryLayer(
                    role=recipe.role,
                    r=r,
                    z=z,
                    kind=kind,
                    label=_channel_label(ods, label_template, index, "")
                    if label_template
                    else "",
                    style=style,
                )
            )
    return GeometryLayers(
        layers=tuple(layers),
        x_label=recipe.x_label,
        y_label=recipe.y_label,
        title=options.get("title", recipe.title),
    )



#: Normalised-flux steps of the ``surfaces`` style: nine internal surfaces.
_PSI_SURFACE_STEPS = np.linspace(0.1, 0.9, 9)


def _psi_axis_boundary(ods: Any, time_slice: int) -> tuple[float, float] | None:
    """``(psi_axis, psi_boundary)`` of a slice, as stored, else from profiles_1d."""
    base = f"equilibrium.time_slice.{time_slice}"
    axis = _finite_scalar(_get(ods, f"{base}.global_quantities.psi_axis"))
    boundary = _finite_scalar(_get(ods, f"{base}.global_quantities.psi_boundary"))
    if axis is None or boundary is None:
        psi = _array(ods, f"{base}.profiles_1d.psi")
        if psi is None or psi.size < 2:
            return None
        axis, boundary = float(psi[0]), float(psi[-1])
    if axis == boundary:
        return None
    return axis, boundary


def _inside_polygon(r: np.ndarray, z: np.ndarray, outline_r: np.ndarray, outline_z: np.ndarray) -> np.ndarray:
    """Boolean ``(len(z), len(r))`` grid of points inside a closed outline (ray casting)."""
    rr, zz = np.meshgrid(np.asarray(r, dtype=float), np.asarray(z, dtype=float))
    inside = np.zeros(rr.shape, dtype=bool)
    xs, ys = np.asarray(outline_r, dtype=float), np.asarray(outline_z, dtype=float)
    n = xs.size
    for i in range(n):
        x0, y0, x1, y1 = xs[i], ys[i], xs[(i + 1) % n], ys[(i + 1) % n]
        if y0 == y1:
            continue
        crosses = (zz > min(y0, y1)) & (zz <= max(y0, y1))
        x_at = x0 + (zz - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (rr < x_at)
    return inside


def _flux_display(
    ods: Any,
    time_slice: int,
    unit: str | None = None,
    *,
    convention: str | None = None,
    data: Any = None,
):
    """The display resolution of this equilibrium's poloidal flux.

    ``convention`` is the stored family (``"Wb"`` or ``"Wb/rad"``) when the
    caller already resolved it; otherwise the backend probe settles it from
    a declared COCOS index or the data.  ``data`` lets ``unit="auto"`` pick
    by magnitude.  The map, the vacuum map and the slice summary's psi rows
    all pass through here, so they cannot disagree.
    """
    from .convention import psi_convention

    stored = convention or psi_convention(ods, time_slice)
    return resolve_display(stored, unit=unit, subject="equilibrium", data=data)


def _style_psi_field(
    ods: Any,
    field: Field2D,
    time_slice: int,
    style: str,
    *,
    requested: bool = True,
    unit: str | None = None,
    convention: str | None = None,
    **options: Any,
) -> Field2D:
    """Apply a :data:`PSI_STYLES` entry to a raw psi :class:`Field2D`.

    Whatever the style, psi is shown in the display unit the equilibrium's
    stored convention resolves to (mWb for a DD weber file, mWb/rad for a
    legacy per-radian one, or ``unit`` when the caller names one) so the map
    and the slice's stated psi_axis/psi_boundary read alike.  A slice that
    stores no usable axis-to-boundary span (a degenerate reconstruction)
    cannot show surfaces: the default degrades to the filled map, a style
    the caller asked for by name raises.
    """
    if style not in PSI_STYLES:
        raise ValueError(f"style must be one of {', '.join(PSI_STYLES)}; got {style!r}")
    flux_display = _flux_display(ods, time_slice, unit, convention=convention, data=field.values)
    field = dataclasses.replace(
        field,
        values=np.asarray(field.values, dtype=float) * flux_display.scale,
        value_label=f"Poloidal Flux [{flux_display.unit}]",
        display=flux_display,
    )
    # The axis marker and the boundary are overlays now, assembled by
    # _build_field_2d from ``overlay=``.
    overlays = list(field.overlays)
    if style == "filled":
        return dataclasses.replace(field, overlays=tuple(overlays))
    span = _psi_axis_boundary(ods, time_slice)
    if span is None:
        if not requested:
            return dataclasses.replace(field, overlays=tuple(overlays))
        raise ValueError(
            f"style={style!r} needs psi_axis and psi_boundary (or profiles_1d.psi) "
            f"for slice {time_slice}; only style='filled' can draw this slice"
        )
    psi_axis, psi_boundary = (v * flux_display.scale for v in span)
    values = np.asarray(field.values, dtype=float)
    # The plasma's own psi values recur beside the coils, so the plasma levels
    # are confined to the stored boundary when there is one.
    boundary = next((o for o in overlays if o.label == "Boundary"), None)
    region = _inside_polygon(field.r, field.z, boundary.r, boundary.z) if boundary is not None else None
    if style == "normalized":
        normalized = (values - psi_axis) / (psi_boundary - psi_axis)
        return dataclasses.replace(
            field,
            values=normalized,
            value_label=r"Normalized Poloidal Flux $\psi_N$",
            contour_levels=options.get("contour_levels", np.linspace(0.0, 1.0, 11)),
            filled=True,
            overlays=tuple(overlays),
            region=region,
        )
    # surfaces: levels at fixed psi_N steps inside, continued outside in grey.
    step = psi_boundary - psi_axis
    internal = psi_axis + step * _PSI_SURFACE_STEPS
    finite = values[np.isfinite(values)]
    outer_limit = float(finite.max() if step > 0 else finite.min()) if finite.size else psi_boundary
    outside = psi_boundary + step * np.arange(1.0, 40.0) * (_PSI_SURFACE_STEPS[1] - _PSI_SURFACE_STEPS[0]) * 5
    outside = outside[(outside <= outer_limit) if step > 0 else (outside >= outer_limit)]
    if boundary is None:
        # No stored outline: the boundary is the psi_boundary contour itself.
        internal = np.append(internal, psi_boundary)
    return dataclasses.replace(
        field,
        contour_levels=options.get("contour_levels", np.sort(internal)),
        secondary_levels=outside if outside.size else None,
        filled=False,
        overlays=tuple(overlays),
        region=region,
    )


def field_options_for(name: str) -> tuple[str, ...] | None:
    """The ``field=`` vocabulary of plot ``name``, or ``None`` if it takes none."""
    if name == "vacuum_field":
        # Computed, not read from a stored 2-D array, so it is not a
        # FieldRecipe -- but it selects among quantities the same way.
        return VACUUM_FIELD_NAMES
    if name == "vacuum_field_midplane":
        return VACUUM_MIDPLANE_FIELD_NAMES
    if name in PROFILE_FIT_FIELDS:
        return tuple(PROFILE_FIT_FIELDS[name])
    recipe = RECIPES.get(name)
    return tuple(recipe.fields) if isinstance(recipe, FieldRecipe) and recipe.fields else None


def member_options_for(name: str) -> tuple[str, ...] | None:
    """The ``members=`` vocabulary of composite ``name``: its declared panels.

    Only a :class:`PanelRecipe` takes ``members=``; a composite
    built by code draws what it draws, and a leaf plot has no panels to pick.
    """
    recipe = RECIPES.get(name)
    if isinstance(recipe, PanelRecipe):
        return tuple(recipe.members)
    return None


def overlay_options_for(name: str) -> tuple[str, ...] | None:
    """The ``overlay=`` vocabulary of plot ``name``."""
    if name == "machine_geometry_poloidal":
        return MACHINE_OVERLAYS
    if isinstance(RECIPES.get(name), FieldRecipe):
        return POLOIDAL_OVERLAYS
    if name == "camera_visible_image":
        # The view's own entry point declares them; the presets beneath it do
        # not.
        return CAMERA_OVERLAYS
    return None


def overlay_defaults_for(name: str) -> tuple[str, ...]:
    """What plot ``name`` draws over itself when the caller names nothing."""
    if name == "machine_geometry_poloidal":
        return DEFAULT_MACHINE_OVERLAYS
    recipe = RECIPES.get(name)
    if isinstance(recipe, FieldRecipe):
        return DEFAULT_POLOIDAL_OVERLAYS + (("boundary", "axis") if recipe.boundary_paths else ())
    return ()


def _equilibrium_field(recipe: FieldRecipe, options: dict, plot_name: str | None) -> EquilibriumField | None:
    """The field a 2-D map is asked for, validated against the plot's own set."""
    if not recipe.fields:
        if options.get("field") is not None:
            raise ValueError(f"{plot_name or recipe.title} draws one fixed quantity and takes no field=")
        return None
    requested = options.get("field") or recipe.fields[0]
    if requested not in recipe.fields:
        raise ValueError(
            f"{plot_name or recipe.title} takes field= one of {', '.join(recipe.fields)}; "
            f"got {requested!r}"
        )
    return EQUILIBRIUM_FIELDS[requested]


def _mapped_field_values(ods: Any, recipe: FieldRecipe, spec: EquilibriumField, index: int):
    """A 1-D flux function on the 2-D grid, mapped through the slice's own psi.

    The abscissa is the stored ``profiles_1d.psi``, normalised with the
    slice's own axis and boundary -- never the uniform grid the legacy 2-D
    view assumed -- and the map stops at the last closed surface, where the
    profile itself stops.
    """
    base = f"equilibrium.time_slice.{index}"
    psi_2d = _array(ods, recipe.value_path.format(i=index))
    psi_1d = _array(ods, f"{base}.profiles_1d.psi")
    profile = _array(ods, f"{base}.{spec.mapped_from}")
    if psi_2d is None or psi_1d is None or profile is None or psi_1d.size != profile.size:
        return None
    axis = _finite_scalar(_get(ods, f"{base}.global_quantities.psi_axis"))
    edge = _finite_scalar(_get(ods, f"{base}.global_quantities.psi_boundary"))
    axis = float(psi_1d[0]) if axis is None else axis
    edge = float(psi_1d[-1]) if edge is None else edge
    if axis == edge:
        return None
    # The canonical flux-function projection (psi_to_rz); "edge" keeps the
    # clamped profile everywhere and the view blanks beyond the boundary.
    from vaft.process.equilibrium import psi_to_rz

    psi_norm_1d = (psi_1d - axis) / (edge - axis)
    mapped, psi_norm_2d = psi_to_rz(psi_norm_1d, profile, psi_2d, axis, edge, fill_outside="edge")
    return np.where(_closed_region_in_stored_order(ods, recipe, index, psi_norm_2d), mapped, np.nan)


def _closed_region_in_stored_order(ods: Any, recipe: Any, index: int, psi_norm: np.ndarray) -> np.ndarray:
    """Plasma cells of a flux map in its stored orientation.

    ``psi_N <= 1`` alone also holds where psi turns back below the boundary
    value near the coils; the slice's boundary outline decides instead, by the
    same rule the core-profile maps use (``plasma_cell_weights >= 0.5``, #2253,
    #2270).  Without a usable grid the flux threshold is all there is.
    """
    from vaft.process.equilibrium import plasma_cell_weights

    threshold = np.isfinite(psi_norm) & (psi_norm <= 1.0)
    r = _array(ods, recipe.r_path.format(i=index))
    z = _array(ods, recipe.z_path.format(i=index))
    outline_r = _array(ods, f"equilibrium.time_slice.{index}.boundary.outline.r")
    outline_z = _array(ods, f"equilibrium.time_slice.{index}.boundary.outline.z")
    if (
        r is None or z is None or outline_r is None or outline_z is None
        or outline_r.size != outline_z.size
        or int((np.isfinite(outline_r) & np.isfinite(outline_z)).sum()) < 3
    ):
        return threshold
    if recipe.values_order == "rz" and psi_norm.shape == (r.size, z.size):
        return plasma_cell_weights(r, z, psi_norm, outline_r, outline_z) >= 0.5
    if psi_norm.shape == (z.size, r.size):
        return (plasma_cell_weights(r, z, psi_norm.T, outline_r, outline_z) >= 0.5).T
    return threshold


def _derived_2d_for(ods: Any, index: int, field: EquilibriumField) -> Any:
    """The ODS to read ``field`` from: the caller's, or a private derived copy.

    A slice that stores the leaf is read as it is.  Otherwise the field's
    own updater runs on an isolated copy (the ``_derived_profiles_for``
    pattern), so a plot never writes the caller's ODS; ``None`` comes back
    when the slice cannot support the derivation, and the builder says so.
    """
    leaf = f"equilibrium.time_slice.{index}.profiles_2d.0.{field.leaf}"
    if _array(ods, leaf) is not None:
        return ods
    if not field.updater:
        return None
    try:
        import vaft.omas as vaft_omas

        private = _isolated_copy(ods, ("equilibrium",))
        getattr(vaft_omas, field.updater)(private, time_slice=index)
    except Exception:  # noqa: BLE001 - an underivable slice is reported, not raised
        return None
    return private if _array(private, leaf) is not None else None


def _poloidal_overlays(
    ods: Any, names: Sequence[str], *, time_slice: int, boundary_paths: Sequence[str] = ()
) -> list[GeometryLayer]:
    """The requested machine and equilibrium layers, in drawing order."""
    layers: list[GeometryLayer] = []
    if "wall" in names:
        layers.extend(_wall_layers(ods))
    if "passive" in names and entry_supports(ods, "passive_structure_geometry_poloidal"):
        layers.extend(_build_passive_structure_geometry(ods).layers)
    if "coils" in names and entry_supports(ods, "pf_coil_geometry_poloidal"):
        layers.extend(_build_pf_coil_geometry(ods, collective=True).layers)
    if "boundary" in names and boundary_paths:
        boundary_r = _array(ods, boundary_paths[0].format(i=time_slice))
        boundary_z = _array(ods, boundary_paths[1].format(i=time_slice))
        if boundary_r is not None and boundary_z is not None:
            layers.append(GeometryLayer(
                r=boundary_r, z=boundary_z, kind="polygon", label="Boundary",
                style={"color": "feature:boundary"}, role=EQUILIBRIUM_ROLE,
            ))
    if "axis" in names:
        base = f"equilibrium.time_slice.{time_slice}.global_quantities.magnetic_axis"
        axis_r = _finite_scalar(_get(ods, f"{base}.r"))
        axis_z = _finite_scalar(_get(ods, f"{base}.z"))
        if axis_r is not None and axis_z is not None:
            layers.append(GeometryLayer(
                r=np.array([axis_r]), z=np.array([axis_z]), kind="points", label="Magnetic axis",
                style={"marker": "+", "color": "feature:axis", "markersize": 10, "markeredgewidth": 1.5},
                role=EQUILIBRIUM_ROLE,
            ))
    if "x_points" in names:
        layers.extend(_x_point_layers(ods, time_slice))
    if "d_r_sep" in names:
        layers.extend(_d_r_sep_layers(ods, time_slice))
    return layers


def _inside_limiter(limiter: Any, point: Any) -> bool:
    """Whether a saddle lies inside the limiter: one outside it bounds nothing."""
    if limiter is None or np.asarray(limiter.r).size < 3:
        return True
    from matplotlib.path import Path

    return bool(Path(np.column_stack([limiter.r, limiter.z])).contains_point((point.r, point.z)))


def _x_point_layers(ods: Any, time_slice: int) -> list[GeometryLayer]:
    """The saddles of psi on the displayed slice, boundary-relevant ones marked.

    Classified by :func:`vaft.process.equilibrium.derive_boundary_representation`
    from the slice's own flux map: an *active* X-point is a saddle whose flux
    is the boundary flux and whose separatrix the confined region reaches; the
    other saddles of the domain are drawn fainter, labelled as such.
    """
    try:
        from vaft.process.equilibrium import as_equilibrium, derive_boundary_representation

        representation = derive_boundary_representation(as_equilibrium(ods, time_index=time_slice))
    except Exception as exc:  # noqa: BLE001 -- the map is still worth drawing
        warnings.warn(f"x_points overlay: the slice could not be classified ({exc})", stacklevel=3)
        return []
    layers: list[GeometryLayer] = []
    for active, label, style in (
        (True, f"X-point ({representation.topology.value})",
         {"marker": "x", "color": "feature:boundary", "markersize": 10, "markeredgewidth": 2.0}),
        (False, "saddle off the boundary",
         {"marker": "x", "color": "emphasis:low", "markersize": 7, "markeredgewidth": 1.0}),
    ):
        points = [point for point in representation.x_points if bool(point.active) is active]
        if not active:
            points = [point for point in points if _inside_limiter(representation.limiter, point)]
        if points:
            layers.append(GeometryLayer(
                r=np.array([point.r for point in points]), z=np.array([point.z for point in points]),
                kind="points", label=label, style=style, role=EQUILIBRIUM_ROLE,
            ))
    return layers


def _d_r_sep_layers(ods: Any, time_slice: int) -> list[GeometryLayer]:
    """The separatrices, X-point roles and midplane crossings of the slice's dRsep.

    Drawn by :func:`vaft.plot.equilibrium_section.separatrix_balance_layers`
    from :func:`vaft.process.equilibrium.derive_boundary_representation`; the
    plot adds no analysis of its own (#2270).
    """
    try:
        from vaft.plot.equilibrium_section import separatrix_balance_layers
        from vaft.process.equilibrium import as_equilibrium, derive_boundary_representation

        equilibrium = as_equilibrium(ods, time_index=time_slice)
        representation = derive_boundary_representation(equilibrium)
    except Exception as exc:  # noqa: BLE001 -- the map is still worth drawing
        warnings.warn(f"d_r_sep overlay: the slice could not be analysed ({exc})", stacklevel=3)
        return []
    layers = list(separatrix_balance_layers(representation, equilibrium))
    if not layers:
        warnings.warn(
            f"d_r_sep overlay: no separatrix X-point on this slice ({representation.topology.value}; "
            f"{representation.d_r_sep.reason or 'no reason recorded'})",
            stacklevel=3,
        )
    return layers


def _style_scalar_field(field: Field2D, spec: EquilibriumField, unit: str | None) -> Field2D:
    """Scale and label a non-flux 2-D field through the display policy."""
    display = resolve_display(spec.unit, unit=unit, subject="equilibrium", data=field.values)
    return dataclasses.replace(
        field,
        values=np.asarray(field.values, dtype=float) * display.scale,
        value_label=f"{spec.label} [{display.unit}]",
        display=display,
        filled=True,
    )


def _build_field_2d(ods: Any, recipe: FieldRecipe, **options: Any) -> Field2D:
    """A 2-D map, with the requested rational surfaces over it."""
    base = {k: v for k, v in options.items() if k not in RATIONAL_SURFACE_OPTIONS}
    field = _build_field_2d_base(ods, recipe, **base)
    if not recipe.boundary_paths:
        # Only a map of the equilibrium itself owns a q profile to resolve.
        return field
    return _with_rational_contours(field, ods, recipe, options)


def _build_field_2d_base(ods: Any, recipe: FieldRecipe, **options: Any) -> Field2D:
    time_slice = options.get("time_slice", 0)
    plot_name = options.get("_plot_name")
    if "yunit" in options:
        raise ValueError(
            f"{recipe.title or recipe.value_path!r} is a 2-D map with no y-axis unit; "
            "use units= to choose the value unit"
        )
    spec = _equilibrium_field(recipe, options, plot_name)
    # ``style`` belongs to the flux map: every other field is one filled map,
    # so a style asked of it is not an error, it simply does not apply.  That
    # keeps the interactive control usable, where the style control's value
    # travels with every field change.
    style = options.get("style") if spec is None or spec.name in ("psi",) else None
    source = ods
    values = None
    value_path = recipe.value_path
    if spec is not None and spec.mapped_from:
        values = _mapped_field_values(ods, recipe, spec, time_slice)
        if values is None:
            raise ValueError(
                f"field={spec.name!r} needs {spec.mapped_from} and the slice's psi range; "
                f"slice {time_slice} of this input has neither"
            )
    elif spec is not None and spec.name != "psi":
        source = _derived_2d_for(ods, time_slice, spec)
        if source is None:
            raise ValueError(
                f"field={spec.name!r} is neither stored nor derivable for slice {time_slice} "
                f"of this input ({spec.updater or 'no derivation exists'})"
            )
        value_path = f"equilibrium.time_slice.{{i}}.profiles_2d.0.{spec.leaf}"

    r = _array(source, recipe.r_path.format(i=time_slice))
    z = _array(source, recipe.z_path.format(i=time_slice))
    if values is None:
        values = _array(source, value_path.format(i=time_slice))
    if r is None or z is None or values is None:
        raise ValueError(
            f"{value_path.format(i=time_slice)} and its (R, Z) grid are required"
        )
    if recipe.values_order == "rz":
        values = values.T
    elif values.shape != (z.size, r.size):
        values = values.T

    # Overlays: the machine context the caller asked for, plus the boundary and
    # axis that belong to an equilibrium field itself.  A style that confines
    # its levels to the plasma needs the boundary whatever was asked for, since
    # that outline *is* the region.
    owns_equilibrium = bool(recipe.boundary_paths)
    if options.get("overlay") is None:
        names = DEFAULT_POLOIDAL_OVERLAYS + (("boundary", "axis") if owns_equilibrium else ())
    else:
        names = _overlay_option(options, POLOIDAL_OVERLAYS)
    if spec is not None and spec.name == "psi" and (style or PSI_STYLES[0]) != "filled":
        names = tuple(dict.fromkeys(names + ("boundary",)))
    overlays = _poloidal_overlays(
        ods, names, time_slice=time_slice, boundary_paths=recipe.boundary_paths
    )

    field = Field2D(
        r=r,
        z=z,
        values=values,
        value_label=recipe.value_label,
        contour_levels=options.get("contour_levels"),
        overlays=tuple(overlays),
        title=options.get("title", recipe.title if spec is None else spec.label),
    )
    if spec is None:
        if options.get("units") is not None:
            raise ValueError(f"{recipe.title or recipe.value_path!r} takes no units= option")
        return field
    if spec.name != "psi":
        return _style_scalar_field(field, spec, options.get("units"))
    # ``_convention`` is the overview's internal hand-off (the family it
    # resolved once for the map and the text panel); a leading underscore
    # keeps it off the public keyword surface.
    extra = {
        k: v for k, v in options.items()
        if k not in ("time_slice", "style", "units", "field", "overlay", "_convention", "_plot_name")
    }
    return _style_psi_field(
        ods,
        field,
        time_slice,
        style or PSI_STYLES[0],
        requested=style is not None,
        unit=options.get("units"),
        convention=options.get("_convention"),
        **extra,
    )


def _first_channel_with_signal(
    ods: Any, recipe: "SpectrogramRecipe | PowerSpectrumRecipe"
) -> int:
    """The lowest channel index whose signal is actually present.

    Consults the recipe's fallback signal spellings too, so a source that
    stores e.g. ``power`` instead of ``brightness`` still auto-picks a channel.
    Falls back to ``0`` so the caller raises the usual "not available" error
    when no channel carries the signal at all.
    """
    total = _count(ods, recipe.container) if recipe.container else 0
    templates = (recipe.signal_path, *recipe.fallback_signal_paths)
    for index in range(total):
        if any(_array(ods, template.format(i=index)) is not None for template in templates):
            return index
    return 0


#: How a spectrogram's time-frequency map is computed.
#: ``stft`` is scipy's short-time Fourier transform and the default;
#: ``hann_fft`` is VAFT's hand-rolled Hann-window FFT, kept because the VEST
#: Mirnov analyses were written against it; ``cwt`` is a continuous-wavelet
#: scalogram through the optional ``fcwt`` package.
SPECTROGRAM_METHODS = ("stft", "hann_fft", "cwt")

#: The options each method reads, beyond the ones every method takes
#: (``sample_rate``, ``time_range``, ``frequency_range``).
SPECTROGRAM_PARAMETERS: dict[str, tuple[str, ...]] = {
    "stft": ("nperseg", "noverlap", "window", "detrend"),
    "hann_fft": ("window_size", "time_resolution"),
    "cwt": ("frequency_range", "n_frequencies"),
}

#: What a pixel of each method's map is: the three transforms
#: are scaled differently, so the colour bar says which one it shows rather
#: than one bare "Magnitude" for all three.
SPECTROGRAM_VALUE_SCALES: dict[str, str] = {
    # scipy's mode="magnitude" with its default density scaling,
    # |X|/sqrt(fs sum w^2) -- the formula does not fit on a colour bar
    "stft": "STFT amplitude density",
    "hann_fft": "amplitude 2|X|/N",
    "cwt": "CWT |W|",
}


def _spectrogram_value_label(label: str, method: str) -> str:
    """``label`` with the method's scale, e.g. ``Magnitude (STFT |X|)``."""
    return f"{label} ({SPECTROGRAM_VALUE_SCALES[method]})"


#: The window both Fourier methods use when the caller names none.  The same
#: number of samples either way, so switching method changes the algorithm
#: and not, silently, the resolution as well.
_SPECTROGRAM_WINDOW = 500


def _spectrogram_method(options: dict, plot_name: str | None = None) -> str:
    method = options.get("method") or SPECTROGRAM_METHODS[0]
    if method not in SPECTROGRAM_METHODS:
        raise ValueError(
            f"{plot_name or 'a spectrogram'} takes method= one of "
            f"{', '.join(SPECTROGRAM_METHODS)}; got {method!r}"
        )
    return method


#: How bright a frequency row must be, relative to the brightest pixel of the
#: whole map, to count as something the reader can actually see. A `hot_r` or
#: `turbo` map renders anything well below this as background, so rows under it
#: contribute nothing but empty axis.
_SPECTROGRAM_VISIBLE_FRACTION = 0.01


def _default_display_band(result: Any) -> float | None:
    """Return a display ceiling for a spectrogram, or None to show everything.

    A spectrogram is analysed to Nyquist, which for a diagnostic sampled far
    above its physics band means the content occupies the bottom few percent of
    the axis and the default render reads as an empty map. VEST soft X-ray
    digitizers sample near 1 MHz while the plasma content sits below ~30 kHz.

    The ceiling comes from the map itself rather than from a machine constant,
    so nothing VEST-specific is baked into a general renderer: it sits one bin
    above the highest frequency whose brightest pixel still reaches
    :data:`_SPECTROGRAM_VISIBLE_FRACTION` of the map's peak. Above that the
    colormap draws background, so nothing is hidden that was visible.

    A broadband channel keeps its whole axis, because its top rows are as
    bright as its bottom ones. :func:`_display_ceiling` is what decides whether
    to ask at all; this function only answers.

    The brightness of a row is its maximum over time, not its mean: a burst
    confined to a few milliseconds is exactly what these maps are read for, and
    averaging it against a quiet shot would hide it.
    """
    frequency = np.asarray(result.frequency, dtype=float)
    magnitude = np.abs(np.asarray(result.magnitude, dtype=float))
    if frequency.size < 2 or magnitude.ndim != 2 or magnitude.shape[0] != frequency.size:
        return None
    magnitude = np.where(np.isfinite(magnitude), magnitude, 0.0)
    peak = float(magnitude.max())
    if peak <= 0.0:
        return None
    visible = np.nonzero(magnitude.max(axis=1) >= _SPECTROGRAM_VISIBLE_FRACTION * peak)[0]
    if visible.size == 0:
        return None
    highest = int(visible[-1])
    if highest >= frequency.size - 1:
        return None  # the content really does fill the band; show all of it
    # One bin of headroom, so the cut does not sit exactly on the last content.
    return float(frequency[highest + 1])


def _display_ceiling(result: Any, options: dict) -> float | None:
    """The ``max_frequency`` a built spectrogram carries.

    Anything the caller said decides: ``max_frequency`` is used as given, and a
    named ``frequency_range`` is already the analysis band, so cropping inside
    it would hide part of what was asked for and put empty axis below its lower
    edge. Only when neither is present does the map choose its own band.
    """
    if "max_frequency" in options:
        return options["max_frequency"]
    if options.get("frequency_range") is not None:
        return None
    return _default_display_band(result)


def _spectrogram_result(
    time: np.ndarray,
    values: np.ndarray,
    *,
    method: str,
    sample_rate: float,
    options: dict,
    window_hint: int | None = None,
    resolution_hint: int | None = None,
) -> Any:
    """The time-frequency map of one signal by the chosen method.

    Every method returns an object with ``time``/``frequency``/``magnitude``,
    which :meth:`vaft.plot.models.Spectrogram.from_result` consumes, so the
    view model does not know which transform produced it.
    """
    band = options.get("frequency_range")
    if method == "stft":
        from vaft.process.fluctuation import compute_spectrogram

        requested = int(options.get("nperseg") or window_hint or _SPECTROGRAM_WINDOW)
        nperseg = max(2, min(requested, int(values.size)))
        noverlap = options.get("noverlap")
        if noverlap is not None and not 0 <= int(noverlap) < requested:
            # A named overlap the window cannot hold is refused rather than
            # silently clamped.
            raise ValueError(
                f"noverlap must be 0 <= noverlap < nperseg ({requested} samples); got {noverlap!r}"
            )
        # The overlap is a fraction of the window, so a window shortened to the
        # record keeps the caller's fraction; a valid one is no longer capped.
        overlap = 0.5 if noverlap is None else float(noverlap) / requested
        result = compute_spectrogram(
            time, values, sample_rate=sample_rate, nperseg=nperseg,
            overlap=overlap,
            window=options.get("window", "hann"),
            detrend=options.get("detrend", "constant"),
        )
    elif method == "hann_fft":
        from vaft.process import mirnov_spectrogram

        window_size = int(options.get("window_size") or window_hint or _SPECTROGRAM_WINDOW)
        window_size -= window_size % 2
        result = mirnov_spectrogram(
            time, values, sample_rate=sample_rate,
            window_size=window_size,
            time_resolution=int(options.get("time_resolution") or resolution_hint or 1),
        )
    else:
        from vaft.process.soft_x_rays import sxr_cwt_spectrogram

        if band is None:
            raise ValueError(
                "method='cwt' analyses a named band: pass frequency_range=(f0, f1) in Hz"
            )
        low, high = float(band[0]), float(band[1])
        if not 0.0 < low < high:
            raise ValueError(f"frequency_range must be 0 < f0 < f1 in Hz; got {band!r}")
        frequency, magnitude = sxr_cwt_spectrogram(
            values, sample_rate, low, high, int(options.get("n_frequencies", 200))
        )
        return _SpectrogramResult(time=time, frequency=frequency, magnitude=magnitude)
    if band is None:
        return result
    # A named band is the analysis band: the map holds that band and no more,
    # so the colour scale describes what is drawn (the wavelet path can only
    # work this way, and the Fourier ones agree with it).
    keep = (result.frequency >= float(band[0])) & (result.frequency <= float(band[1]))
    return _SpectrogramResult(
        time=result.time, frequency=result.frequency[keep], magnitude=result.magnitude[keep, :]
    )


@dataclasses.dataclass(frozen=True)
class _SpectrogramResult:
    """The three arrays every spectrogram method returns."""

    time: np.ndarray
    frequency: np.ndarray
    magnitude: np.ndarray


def _untimed_axis(size: int, options: Mapping[str, Any], path: str) -> np.ndarray:
    """A time axis in seconds for a signal stored without one, from ``sample_rate=``.

    Refused without a rate: the index axis it used to fall back to was then
    labelled seconds and its frequencies Hz.
    """
    rate = options.get("sample_rate")
    if rate is None or not np.isfinite(float(rate)) or float(rate) <= 0.0:
        raise ValueError(
            f"{path} has no matching time base; pass sample_rate= in Hz so the "
            "time and frequency axes are in seconds and hertz"
        )
    return np.arange(size, dtype=float) / float(rate)


def _build_spectrogram(
    ods: Any, recipe: SpectrogramRecipe, **options: Any
) -> Spectrogram:
    requested = options.get("channel")
    if requested is None:
        # Availability accepts any channel that carries the signal, so the
        # default must be the first one that does.  Real arrays routinely
        # declare geometry for channels whose waveform was never acquired.
        index = _first_channel_with_signal(ods, recipe)
    else:
        index = int(requested)
    candidates = (recipe.signal_path, *recipe.fallback_signal_paths)
    signal = _first_array(ods, candidates, i=index)
    if signal is None:
        raise ValueError(f"{recipe.signal_path.format(i=index)} is not available")
    time = _first_time(ods, recipe.time_paths, i=index)
    timed = time is not None and time.size == signal.size
    if not timed:
        # Without a time base the axes need the caller's rate; otherwise sample
        # indices would be drawn as seconds and cycles per sample as Hz.
        time = _untimed_axis(
            signal.size, options, " or ".join(path.format(i=index) for path in candidates)
        )

    time_range = options.get("time_range")
    if time_range is not None:
        window = (time >= float(time_range[0])) & (time <= float(time_range[1]))
        time, signal = time[window], signal[window]

    sample_rate = options.get("sample_rate")
    if sample_rate is None:
        steps = np.diff(time)
        positive = steps[steps > 0]
        if not positive.size:
            raise ValueError(
                f"{recipe.signal_path.format(i=index)} has no increasing time samples "
                "to derive a sample rate from; pass sample_rate= in Hz"
            )
        sample_rate = 1.0 / float(np.median(positive))
    method = _spectrogram_method(options, options.get("_plot_name"))
    result = _spectrogram_result(
        time, signal, method=method, sample_rate=float(sample_rate), options=options
    )
    ceiling = _display_ceiling(result, options)
    model = Spectrogram.from_result(
        result,
        max_frequency=ceiling,
        cmap=options.get("cmap", "hot_r"),
        title=_channel_label(ods, recipe.label_path, index, f"channel {index}"),
        value_label=_spectrogram_value_label(recipe.value_label, method),
        **_spectrogram_ridge(result, options, ceiling),
    )
    request = _mode_overlay_request(options)
    if request is None:
        return model
    if not timed:
        _warn_at_caller(
            f"mode_overlay is not drawn: {recipe.signal_path.format(i=index)} has no time base, "
            "so predicted tracks cannot be paired with it by time"
        )
        return model
    # The map's own time axis (window centres), not the raw signal span: a
    # track is drawn only where there is a spectrogram column under it.
    window = (float(model.time[0]), float(model.time[-1])) if model.time.size else (np.nan, np.nan)
    return _with_mode_overlay(model, ods, request, window)


def _spectrogram_ridge(result: Any, options: dict, ceiling: float | None) -> dict[str, Any]:
    """The ``ridge_*`` fields of a spectrogram when ``track=`` asks for one.

    ``track=True`` searches the drawn band -- ``frequency_range`` if named, else
    from the first non-zero bin to the display ceiling -- and ``track=(f0, f1)``
    names the search band in Hz.  ``max_jump`` (Hz) is the continuity limit
    between windows.  The ridge is
    :func:`vaft.process.fluctuation.track_dominant_frequency` of the map drawn.
    """
    track = options.get("track")
    if track is None or track is False:
        return {}
    frequency = np.asarray(result.frequency, dtype=float)
    if track is True:
        band = options.get("frequency_range")
        if band is not None:
            search = (float(band[0]), float(band[1]))
        else:
            positive = frequency[frequency > 0]
            if positive.size < 2:
                return {}
            top = float(ceiling) if ceiling is not None else float(positive[-1])
            search = (float(positive[0]), top)
    else:
        search = (float(track[0]), float(track[1]))
    from vaft.process.fluctuation import track_dominant_frequency

    ridge = track_dominant_frequency(
        result, search_range=search, max_jump=options.get("max_jump"),
    )
    jump = options.get("max_jump")
    label = f"ridge {search[0] / 1e3:.3g}-{search[1] / 1e3:.3g} kHz" + (
        f", |jump| <= {float(jump) / 1e3:.3g} kHz" if jump is not None else ""
    )
    return {"ridge_time": ridge.time, "ridge_frequency": ridge.frequency, "ridge_label": label}


# --- mode-frequency overlay -----------------------------------------------------

#: The option that overlays predicted mode-frequency tracks on a spectrogram:
#: ``mode_overlay=[(m, n), ...]``.  Declared-only
#: (:data:`vaft.plot.backend.options.DECLARED_ONLY_OPTIONS`): only the plots in
#: :data:`MODE_OVERLAY_PLOTS` take it.
MODE_OVERLAY_OPTIONS = ("mode_overlay",)

#: The fluctuation spectrograms that draw ``mode_overlay=`` tracks.  The
#: prediction itself (:func:`vaft.process.mode_frequency.mode_frequency_tracks`)
#: is diagnostic-independent; a spectrogram joins this set when its overlay
#: is wanted there.
MODE_OVERLAY_PLOTS = frozenset({"mirnov_spectrogram"})

#: The model the overlay draws, named in the legend and the metadata.
MODE_OVERLAY_MODEL = "toroidal_rotation"

#: Palette slots of the overlay tracks: every slot but the tracked ridge's (2).
_MODE_OVERLAY_COLOURS = (0, 1, 3, 4, 5, 6, 7, 8, 9)
_MODE_OVERLAY_BRANCH_STYLES = ("--", ":", "-.")


def mode_overlay_reads(name: str) -> tuple[str, ...]:
    """The DD inputs ``mode_overlay=`` of plot ``name`` reads beyond the spectrogram's own.

    The equilibrium that places ``|q| = m/n`` (q, psi and its range, the
    toroidal coordinate, the outboard radius a velocity is divided by -- or,
    on a slice that stores no ``r_outboard``, the 2-D flux map, boundary
    outline and magnetic axis it is derived from) and the core-profile
    rotation, by preference ``rotation_frequency_tor`` then
    ``velocity.toroidal`` (``velocity_tor`` in older files), on either flux
    grid, with the profile's ``grid.psi`` that tells a genuine ``rho_tor_norm``
    from the ``sqrt(psi_N)`` proxy.

    ``test/test_plot_recipe_reads.py`` records what the overlay actually reads
    and fails on a read missing here.
    """
    if name not in MODE_OVERLAY_PLOTS:
        return ()
    eq = "equilibrium.time_slice.{i}"
    cp = "core_profiles.profiles_1d.{i}"
    return (
        f"{eq}.time", "equilibrium.time",
        f"{eq}.profiles_1d.q", f"{eq}.profiles_1d.psi", f"{eq}.profiles_1d.rho_tor_norm",
        f"{eq}.profiles_1d.r_outboard",
        f"{eq}.global_quantities.psi_axis", f"{eq}.global_quantities.psi_boundary",
        f"{eq}.profiles_2d.{{j}}.grid.dim1", f"{eq}.profiles_2d.{{j}}.grid.dim2",
        f"{eq}.profiles_2d.{{j}}.psi", f"{eq}.boundary.outline.r",
        f"{eq}.global_quantities.magnetic_axis.r", f"{eq}.global_quantities.magnetic_axis.z",
        f"{cp}.time", "core_profiles.time",
        f"{cp}.grid.rho_tor_norm", f"{cp}.grid.rho_pol_norm", f"{cp}.grid.psi",
        f"{cp}.ion.{{j}}.rotation_frequency_tor", f"{cp}.ion.{{j}}.velocity.toroidal",
        f"{cp}.ion.{{j}}.velocity_tor",
    )


def _mode_overlay_request(options: Mapping[str, Any]) -> tuple[tuple[int, int], ...] | None:
    """The ``(m, n)`` modes asked of a spectrogram, or ``None`` when none were.

    A malformed request raises: it is the caller's error, not missing data.
    """
    raw = options.get("mode_overlay")
    if raw is None:
        return None
    from vaft.process.mode_frequency import _modes

    try:
        return _modes(raw)
    except ValueError as exc:
        raise ValueError(f"mode_overlay= takes (m, n) pairs, e.g. [(2, 1), (4, 2)]: {exc}") from None


def _finite_list(values: Any) -> list[float | None]:
    """An array as a JSON list, NaN as ``None``."""
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values, dtype=float)]


def _with_mode_overlay(
    model: Spectrogram, ods: Any, modes: tuple[tuple[int, int], ...], window: tuple[float, float]
) -> Spectrogram:
    """``model`` with the predicted tracks of ``modes`` drawn over it.

    The tracks come from :func:`vaft.process.mode_frequency.mode_frequency_tracks`;
    this only presents them.  ``|f_pred|`` is drawn, on the equilibrium times,
    clipped to the spectrogram's own time axis (``window``): the prediction is paired with
    the spectrogram by time, and invalid samples stay gaps.  Missing inputs
    warn and return ``model`` unchanged.
    """
    from vaft.process.mode_frequency import mode_frequency_tracks

    try:
        result = mode_frequency_tracks(ods, modes, model=MODE_OVERLAY_MODEL)
    except ValueError as exc:
        _warn_at_caller(f"mode_overlay is not drawn: {exc}")
        return model

    start, stop = window
    lines: list[SpectrogramTrack] = []
    records: list[dict[str, Any]] = []
    branches: dict[tuple[int, int], int] = {}
    for track in result.tracks:
        branches[(track.m, track.n)] = branches.get((track.m, track.n), 0) + 1
    for track in result.tracks:
        pair = (track.m, track.n)
        inside = (track.time >= start) & (track.time <= stop)
        frequency = np.where(inside & track.valid, np.abs(track.predicted_frequency), np.nan)
        # The line is |n f_phi|, so the multiplier is |n|: a hypothesis with a
        # negative n (the sign of n is a frame choice -- a fit in the VEST
        # clock frame carries the opposite sign to IMAS phi) is drawn at the
        # same magnitude as its mirror and must not read "-1 × f_φ" over a
        # positive line.  The signed n stays in the mode name and the metadata.
        label = f"{track.m}/{track.n} (q = {track.q:g}): {abs(track.n)} × f_φ"
        if branches[pair] > 1:
            label += f", root {track.branch + 1}"
        drawn = bool(np.any(np.isfinite(frequency)))
        if drawn:
            colour = _MODE_OVERLAY_COLOURS[modes.index(pair) % len(_MODE_OVERLAY_COLOURS)]
            lines.append(SpectrogramTrack(
                time=track.time, frequency=frequency, label=label,
                style={
                    "color": palette(colour),
                    "linestyle": _MODE_OVERLAY_BRANCH_STYLES[track.branch % len(_MODE_OVERLAY_BRANCH_STYLES)],
                    "linewidth": 1.4, "marker": "o", "markersize": 3,
                },
            ))
        elif all(status == "no_surface" for status in track.status) and track.branch == 0:
            _warn_at_caller(
                f"mode_overlay {track.m}/{track.n}: |q| = {track.q:g} does not occur in any equilibrium "
                "slice; no track is drawn for it"
            )
        else:
            counts: dict[str, int] = {}
            for status, here in zip(track.status, inside):
                key = status if here else "outside_spectrogram_window"
                counts[key] = counts.get(key, 0) + 1
            _warn_at_caller(
                f"mode_overlay {label}: no valid prediction inside the spectrogram window "
                f"[{start:g}, {stop:g}] s ({', '.join(f'{k}: {v}' for k, v in sorted(counts.items()))}); "
                "no track is drawn"
            )
        records.append({
            "label": label, "m": track.m, "n": track.n, "q": track.q, "branch": track.branch,
            "drawn": drawn,
            "time": _finite_list(track.time),
            "psi_norm": _finite_list(track.psi_norm),
            "rho_tor_norm": _finite_list(track.rho_tor_norm),
            "r_outboard": _finite_list(track.r_outboard),
            "toroidal_rotation_frequency": _finite_list(track.toroidal_rotation_frequency),
            "predicted_frequency": _finite_list(track.predicted_frequency),
            "status": list(track.status),
        })
    metadata = dict(model.metadata)
    metadata["mode_overlay"] = {
        "model": result.model,
        "modes": [list(pair) for pair in result.modes],
        "drawn": "|predicted_frequency| on the equilibrium times inside the analysed window",
        "window": [start, stop],
        "provenance": result.provenance,
        "tracks": records,
    }
    return dataclasses.replace(
        model, tracks=tuple(model.tracks) + tuple(lines),
        tracks_title=f"predicted ({result.model} model)", metadata=metadata,
    )


#: Options only a spectrogram reads; a power spectrum refuses them.
_SPECTROGRAM_ONLY_OPTIONS = (
    "method", "window_size", "time_resolution", "n_frequencies", "frequency_range",
    "max_frequency", "track", "max_jump", "overlap",
)


def _build_power_spectrum(
    ods: Any, recipe: PowerSpectrumRecipe, **options: Any
) -> PowerSpectrum:
    """Build a PSD view model from one channel of an ODS.

    Reference slopes and frequency markers are passed through from the caller
    untouched; this adapter never supplies one of its own.  The signal is
    analysed as stored: for a Mirnov voltage that means the PSD of ``dB/dt``, not
    of ``B`` -- integrate first if you want a field spectrum.
    """
    from vaft.process.fluctuation import compute_psd, fit_power_law_spectrum

    # Spectrogram options the global schema accepts but a Welch PSD has no use
    # for are refused by name rather than dropped in silence.
    foreign = sorted(
        key for key in _SPECTROGRAM_ONLY_OPTIONS if options.get(key) is not None and options[key] is not False
    )
    if foreign:
        raise ValueError(
            f"the power spectrum of {recipe.signal_path} is a Welch PSD and takes no "
            f"{', '.join(foreign)}; its analysis options are sample_rate, window, nperseg, "
            "noverlap, detrend and time_range"
        )

    requested = options.get("channel")
    if requested is None:
        index = _first_channel_with_signal(ods, recipe)
    else:
        index = int(requested)
    candidates = (recipe.signal_path, *recipe.fallback_signal_paths)
    signal = _first_array(ods, candidates, i=index)
    if signal is None:
        raise ValueError(f"{recipe.signal_path.format(i=index)} is not available")
    time = _first_time(ods, recipe.time_paths, i=index)
    if time is None or time.size != signal.size:
        raise ValueError(
            f"a matching time axis for {recipe.signal_path.format(i=index)} is not "
            "available; a PSD needs a real timebase to set its frequency axis"
        )

    time_range = options.get("time_range")
    if time_range is not None:
        window = (time >= float(time_range[0])) & (time <= float(time_range[1]))
        time, signal = time[window], signal[window]

    spectrum = compute_psd(
        time,
        signal,
        sample_rate=options.get("sample_rate"),
        window=options.get("window", "hann"),
        nperseg=options.get("nperseg"),
        noverlap=options.get("noverlap"),
        detrend=options.get("detrend", "constant"),
    )

    fits = []
    for f_range in options.get("fit_ranges", ()):
        fit = fit_power_law_spectrum(spectrum.frequency, spectrum.psd, f_range=f_range)
        edges = np.array(fit.frequency_range, dtype=float)
        fits.append(
            Series(
                x=edges,
                y=10.0**fit.intercept * edges**fit.alpha,
                label=f"fit {fit.alpha:.2f} (R^2={fit.r_squared:.3f})",
                style={"linestyle": "-", "linewidth": 1.5},
            )
        )

    slopes = tuple(
        item if isinstance(item, ReferenceSlope) else ReferenceSlope(slope=float(item))
        for item in options.get("reference_slopes", ())
    )

    return PowerSpectrum(
        frequency=spectrum.frequency,
        psd=spectrum.psd,
        fits=tuple(fits),
        reference_slopes=slopes,
        marker_frequencies=tuple(options.get("marker_frequencies", ())),
        # ``label`` is taken by render() for entry naming, so the trace label
        # has its own option; it matters when several channels share one axes.
        label=str(options.get("series_label", "")),
        y_label=recipe.value_label,
        title=options.get(
            "title", _channel_label(ods, recipe.label_path, index, f"channel {index}")
        ),
    )


def _build_panels(
    entries: Sequence[tuple[str, Any]], recipe: PanelRecipe, **options: Any
) -> Panels:
    # A composite nested inside another composite is still a composite, so drop
    # any inherited flag before re-adding it for this level's members.
    options.pop("_panel_member", None)
    # ``members=`` picks panels by name.  It keeps the declared
    # order rather than the caller's, so a composite's shape does not depend
    # on how a selection was spelled, and it never resurrects a panel the
    # input cannot support: a chosen member without data is left out the way
    # every unavailable member is, with the reason in the error
    # if nothing is left.  An empty choice means the default -- every
    # available member -- because a control that has been toggled all the
    # way off should show the overview again, not an empty figure.
    chosen = _member_choice(recipe, options.pop("members", None))
    member_options, member_style = split_options(recipe.member_defaults)
    members = []
    timed: list[str] = []
    windowed: list[str] = []
    for name in recipe.members:
        if chosen is not None and name not in chosen:
            continue
        if not any(entry_supports(ods, name) for _, ods in entries):
            continue
        merged = {**member_options, **options}
        # An overlay applies to the members that can carry it: a composite
        # asked for the equilibrium's prediction annotates its magnetics
        # panels and leaves the PF-current panel alone.
        if merged.get("synthetic") and name not in SYNTHETIC_CONSTRAINTS:
            merged.pop("synthetic")
        # Likewise for a spectral-line selector: it applies to the members that
        # read one and leaves the plasma-current panel beside them alone.
        if not _reads_processed_line(RECIPES.get(name)):
            for option in EMISSION_OPTIONS:
                merged.pop(option, None)
        # And for an instant: it selects the slice of the members that draw
        # one and leaves a time history beside them whole.
        if not time_axis_of(name):
            merged.pop("time", None)
        elif merged.get("time") is not None:
            timed.append(name)
        # And for a window: it limits the members that draw a time history
        # and leaves a profile or a map beside them alone.
        if not takes_time_range(name):
            merged.pop("time_range", None)
        elif merged.get("time_range") is not None:
            windowed.append(name)
        members.append(build_model(name, entries, _panel_member=True, **merged))
    if members and options.get("time") is not None and not timed:
        # The member that would have taken it has no data here, so what is
        # left is time histories: say so rather than draw them unchanged.
        raise ValueError(
            "time= selects nothing in this overview: none of the panels this input "
            "supports draws a single instant (takes no time= here)"
        )
    if members and options.get("time_range") is not None and not windowed:
        raise ValueError(
            "time_range= windows nothing in this overview: none of the panels this "
            "input supports draws a time history (takes no time_range= here)"
        )
    if not members:
        raise ValueError(
            "none of the panels "
            + ", ".join(chosen if chosen is not None else recipe.members)
            + " have data in this input"
        )
    if "title" in options:
        suptitle = options["title"]
    else:
        suptitle = recipe.suptitle
        shot = _entry_shot(entries)
        if suptitle and shot:
            suptitle = f"{suptitle} #{shot}"
    return Panels(
        models=tuple(members),
        # The declared column count, never wider than what is drawn.
        ncols=max(1, min(recipe.ncols, len(members))),
        share_x=recipe.share_x,
        suptitle=suptitle,
        member_styles=tuple(dict(member_style) for _ in members),
    )


def _member_choice(recipe: PanelRecipe, requested: Any) -> tuple[str, ...] | None:
    """The members a ``members=`` request names, validated, or ``None`` for all."""
    if requested is None:
        return None
    names = (requested,) if isinstance(requested, str) else tuple(requested)
    if not names:
        return None
    unknown = [name for name in names if name not in recipe.members]
    if unknown:
        raise ValueError(
            f"members {unknown} are not panels of this overview; its members are "
            + ", ".join(recipe.members)
        )
    return tuple(dict.fromkeys(str(name) for name in names))


#: Keyword arguments that shape the *model* -- what is extracted -- as opposed
#: to the renderer keyword arguments that shape how it is drawn.  The names
#: come from the validated schema in :mod:`vaft.plot.backend.options`; this
#: alias keeps the historical import working.
from .options import EXTRACTION_OPTIONS, split_options  # noqa: E402

LAYOUTS = ("overlay", "subplots", "grouped")


def _layout_columns(count: int, requested: Any = None) -> int:
    """Columns for a subplots grid: a function of the panel count alone.

    Deterministic in the resolved selection: one column
    up to six panels, two up to sixteen, three up to thirty-six, four beyond.
    ``ncols=`` overrides.
    """
    if requested is not None:
        return max(1, int(requested))
    return 1 if count <= 6 else 2 if count <= 16 else 3 if count <= 36 else 4


def _share_x_for(models: Sequence[LineSeries]) -> bool:
    """Share x only when every panel's time range overlaps the others.

    Sharing across a mixed array -- Mirnov coils sampled over 0.26-0.34 s beside
    IMPA probes sampled over 0-1 s -- stretches every panel to the widest base
    and hides the signal, so x is shared only when each panel keeps at least
    half of its own range inside the common window.
    """
    ranges = []
    for model in models:
        xs = [s.x for s in model.series if s.x.size]
        if xs:
            ranges.append((min(float(x.min()) for x in xs), max(float(x.max()) for x in xs)))
    if len(ranges) < 2:
        return True
    low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
    if high <= low:
        return False
    return all((high - low) >= 0.5 * (hi - lo) for lo, hi in ranges if hi > lo)


def _lay_out(
    model: LineSeries, layout: str, *, entries, recipe: LineRecipe, options: dict,
    suptitle: str,
) -> LineSeries | Panels:
    """Arrange an already-resolved set of traces.

    Layout never changes which channels were selected; it only decides how the
    same traces are presented, and the figure's structure follows from the
    layout and the resolved selection alone.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}; got {layout!r}")
    if layout == "overlay":
        return model
    # Every panel keeps the window and the scale the caller asked for: a split
    # layout used to drop both, so x_limits/time_range/log_y worked only overlaid.
    common = dict(x_label=model.x_label, x_unit=model.x_unit, y_label=model.y_label,
                  y_unit=model.y_unit, display=model.display, x_limits=model.x_limits,
                  log_y=model.log_y, reference_lines=model.reference_lines)

    if layout == "subplots":
        # One panel per channel, in resolved order; several shots of one channel
        # share that channel's panel (section 17).
        by_channel: dict[str, list[Series]] = {}
        for trace in model.series:
            by_channel.setdefault(trace.channel or trace.label, []).append(trace)
        panels = [LineSeries(series=tuple(traces), title=key, **common)
                  for key, traces in by_channel.items()]
        return Panels(models=tuple(panels), ncols=_layout_columns(len(panels), options.get("ncols")),
                      share_x=_share_x_for(panels), suptitle=suptitle)

    # grouped: one panel per canonical region of this family, canonical order.
    if recipe.index != "channel":
        raise ValueError("grouped layout applies to multi-channel plots only")
    from vaft.plot.selection import INBOARD, OUTBOARD, UNCLASSIFIED, classify_regions, radial_divider

    container = _container_of(recipe.y_path, "{i}")
    # A family infers its divider from its own geometry (vaft.plot.selection),
    # and two shots need not share one, so each entry's traces are classified
    # against that entry's split.  An entry with no split cannot be grouped,
    # whatever another entry's geometry allows.
    splits: dict[str, Any] = {}
    for label, ods in entries:
        r_all, _ = _channel_positions(ods, container, _count(ods, container))
        split = radial_divider(r_all)
        if not split:
            which = f" in entry {label!r}" if len(entries) > 1 else ""
            raise ValueError(
                f"grouped layout is unsupported for {container}{which}: its channels "
                "sit at one radius, so there is no inboard/outboard to group by"
            )
        splits[str(label)] = split
    groups: dict[str, list[Series]] = {INBOARD: [], OUTBOARD: [], UNCLASSIFIED: []}
    for trace in model.series:
        split = splits.get(trace.entry)
        if split is None and len(splits) == 1:
            split = next(iter(splits.values()))
        region = (classify_regions([trace.position[0]], split=split)[0]
                  if trace.position is not None and split is not None else UNCLASSIFIED)
        groups[region].append(trace)
    panels = [LineSeries(series=tuple(traces), title=region, **common)
              for region, traces in groups.items() if traces]
    return Panels(models=tuple(panels), ncols=_layout_columns(len(panels), options.get("ncols")),
                  share_x=_share_x_for(panels), suptitle=suptitle)


def _build_limiter_shunt_currents(ods: Any, **options: Any) -> Panels:
    """Build one current panel per VEST limiter monitor.

    Limiter shunts intentionally store only voltage in the ODS.  The current is
    therefore derived at plot time from the documented effective V/I
    ``resistance`` coefficient, leaving the IMAS tree free of a non-standard
    ``magnetics.shunt[].current`` path.
    """
    from vaft.machine_mapping.magnetics import LIMITER_SHUNT_CHANNELS

    extracted: list[tuple[str, np.ndarray | None, np.ndarray | None]] = []
    for index, channel in enumerate(LIMITER_SHUNT_CHANNELS):
        base = f"magnetics.shunt.{index}"
        name = _get(ods, f"{base}.name") or channel["name"]
        voltage = _array(ods, f"{base}.voltage.data")
        time = _first_time(ods, (f"{base}.voltage.time", "magnetics.time"))
        resistance = _get(ods, f"{base}.resistance")
        try:
            coefficient = float(np.asarray(resistance, dtype=float).ravel()[0])
        except (IndexError, TypeError, ValueError):
            coefficient = 0.0
        if (
            voltage is not None
            and time is not None
            and time.size == voltage.size
            and np.isfinite(coefficient)
            and coefficient != 0.0
        ):
            extracted.append((str(name), time, voltage / coefficient))
        else:
            extracted.append((str(name), None, None))
    currents = [current for _, _, current in extracted if current is not None]
    if not currents:
        raise ValueError(
            "no limiter-shunt voltage data with a valid resistance is available"
        )
    # One display resolution across all panels so the shared unit is consistent.
    x_display = _resolve_axis_display(
        "s", unit=options.get("xunit"), subject="limiter_current",
        series_values=[time for _, time, cur in extracted if cur is not None],
    )
    y_display = _resolve_axis_display(
        "A", unit=options.get("yunit"), subject="limiter_current",
        series_values=currents,
    )
    panels: list[LineSeries] = []
    for name, time, current in extracted:
        traces: tuple[Series, ...] = ()
        if current is not None:
            traces = (
                Series(x=time * x_display.scale, y=current * y_display.scale),
            )
        panels.append(
            LineSeries(
                series=traces,
                x_label="Time",
                x_unit=x_display.unit,
                y_label="Limiter Current",
                y_unit=y_display.unit,
                title=name,
                x_limits=options.get("x_limits"),
                display=y_display,
            )
        )
    return Panels(
        models=tuple(panels),
        share_x=True,
        suptitle=options.get("title", "Limiter Currents"),
    )


RECIPES["limiter_current_time"] = CallableRecipe(
    builder=_build_limiter_shunt_currents,
    description="VEST limiter currents derived from shunt voltage / resistance.",
    reads=("magnetics.shunt.{i}.name", "magnetics.shunt.{i}.resistance", "magnetics.shunt.{i}.voltage.data", "magnetics.shunt.{i}.voltage.time", "magnetics.time"),
    backend=NEUTRAL,
)


_VERIFICATION_FAMILIES = (
    ("bpol_probe", "Poloidal probes", "mT", 1e3, True),
    ("flux_loop", "Flux loops", "mWb", 1e3, True),
    ("pf_current", "PF currents", "kA", 1e-3, True),
)

#: The constraint views read the kinetic family too; the
#: verification overlay stays magnetic.  Mirrors
#: ``vaft.omas.efit_quality.CONSTRAINT_FAMILIES`` without importing it here.
_CONSTRAINT_FAMILIES = _VERIFICATION_FAMILIES + (
    ("pressure", "Kinetic pressure", "Pa", 1.0, True),
)


# Constraint extraction lives with the metrics that consume it
# (:mod:`vaft.omas.efit_quality`), so the recipes and the goodness-of-fit
# numbers can never disagree about what a channel's state or residual is.
# Reached lazily: this module imports nothing from a data-model namespace at
# import time, and these builders run only for an OMAS input.
def _efit_quality():
    from vaft.omas import efit_quality

    return efit_quality


def _constraint_state(*args, **kwargs):
    return _efit_quality().constraint_state(*args, **kwargs)


def _constraint_table(*args, **kwargs):
    return _efit_quality().constraint_table(*args, **kwargs)


def _fitted_mask(*args, **kwargs):
    return _efit_quality().fitted_mask(*args, **kwargs)


def _slice_times(*args, **kwargs):
    return _efit_quality().slice_times(*args, **kwargs)


class _LazyStates:
    """``CONSTRAINT_STATES`` without importing ``vaft.omas`` at module import."""

    def __iter__(self):
        return iter(_efit_quality().CONSTRAINT_STATES)

    def __contains__(self, item):
        return item in _efit_quality().CONSTRAINT_STATES

    def __getitem__(self, item):
        return _efit_quality().CONSTRAINT_STATES[item]

    def __len__(self):
        return len(_efit_quality().CONSTRAINT_STATES)

    def __eq__(self, other):
        return _efit_quality().CONSTRAINT_STATES == other

    def __hash__(self):
        return hash(_efit_quality().CONSTRAINT_STATES)


CONSTRAINT_STATES = _LazyStates()
ConstraintTable = "vaft.omas.efit_quality.ConstraintTable"  # annotation-only alias


def _scalar(value: Any, scale: float = 1.0) -> float:
    try:
        return float(np.asarray(value)) * scale
    except (TypeError, ValueError):
        return float("nan")


def _verification_constraint_panel(
    ods: Any,
    *,
    time_slice: int,
    family: str,
    title: str,
    unit: str,
    scale: float,
    is_array: bool,
    show_uncertainty: bool = False,
) -> LineSeries:
    table = _constraint_table(
        ods, time_slice=time_slice, family=family, is_array=is_array, scale=scale
    )
    # This panel compares the two sides of the fit, so a channel without both a
    # finite measured and a finite reconstructed value has nothing to compare.
    keep = np.isfinite(table.measured) & np.isfinite(table.reconstructed)
    x = table.index[keep]
    measured_array = table.measured[keep]
    reconstructed_array = table.reconstructed[keep]
    uncertainty_array = table.uncertainty[keep]

    # Normalized by the RMS of the measurement, not by a residual baseline, so
    # this is a percentage of signal amplitude rather than a skill score.
    denominator = rms(measured_array)
    relative_error = (
        100.0 * rms(reconstructed_array - measured_array) / denominator
        if np.isfinite(denominator) and denominator != 0.0
        else np.nan
    )
    finite_weights = table.weight[keep]
    finite_weights = finite_weights[np.isfinite(finite_weights)]
    weight_text = f", W={np.mean(finite_weights):.2e}" if finite_weights.size else ""
    error_text = f"{relative_error:.2f}%" if np.isfinite(relative_error) else "n/a"
    measured_yerr = (
        uncertainty_array
        if show_uncertainty
        and uncertainty_array.size
        and np.all(np.isfinite(uncertainty_array))
        else None
    )
    return LineSeries(
        series=(
            Series(
                x=x,
                y=measured_array,
                yerr=measured_yerr,
                label="Measured",
                style={"color": "role:measured", "marker": "o", "linestyle": "none"},
            ),
            Series(
                x=x,
                y=reconstructed_array,
                label="Reconstructed",
                style={"color": "role:reconstructed", "marker": "o", "linestyle": "none"},
            ),
        ),
        x_label="Constraint index",
        y_label=title,
        y_unit=unit,
        title=f"{title}: relative RMS error {error_text}{weight_text}",
    )


def _build_equilibrium_verification(ods: Any, **options: Any) -> Panels:
    time_slice = int(options.get("time_slice", 0))
    panels = [
        _verification_constraint_panel(
            ods,
            time_slice=time_slice,
            family=family,
            title=title,
            unit=unit,
            scale=scale,
            is_array=is_array,
            show_uncertainty=bool(options.get("show_uncertainty", False)),
        )
        for family, title, unit, scale, is_array in _VERIFICATION_FAMILIES
    ]
    field_recipe = RECIPES["equilibrium_field_psi"]
    raw_field = _build_field_2d(
        ods,
        field_recipe,
        time_slice=time_slice,
        contour_levels=options.get("contour_levels", np.linspace(0.0, 1.0, 16)),
        # A verification panel shows the fit against the vessel, not the
        # machine's coils.
        overlay=("wall", "boundary", "axis"),
    )
    root = f"equilibrium.time_slice.{time_slice}"
    psi_axis = float(_get(ods, f"{root}.global_quantities.psi_axis", np.nan))
    psi_boundary = float(
        _get(ods, f"{root}.global_quantities.psi_boundary", np.nan)
    )
    delta_psi = psi_boundary - psi_axis
    if not np.isfinite(delta_psi) or delta_psi == 0.0:
        raise ValueError("valid psi_axis and psi_boundary are required")
    psi_norm = (raw_field.values - psi_axis) / delta_psi
    # Filled psi_N is meaningful inside the last closed flux surface.  A value
    # threshold alone also selects disconnected coil-local contours, so mask
    # geometrically with EFIT's reconstructed LCFS.
    boundary_r = _array(ods, f"{root}.boundary.outline.r")
    boundary_z = _array(ods, f"{root}.boundary.outline.z")
    if boundary_r is not None and boundary_z is not None:
        from matplotlib.path import Path as MplPath

        rr, zz = np.meshgrid(raw_field.r, raw_field.z)
        inside = MplPath(np.column_stack((boundary_r, boundary_z))).contains_points(
            np.column_stack((rr.ravel(), zz.ravel()))
        ).reshape(rr.shape)
    else:
        inside = (psi_norm >= 0.0) & (psi_norm <= 1.0)
    psi_norm = np.where(
        inside & (psi_norm >= 0.0) & (psi_norm <= 1.0), psi_norm, np.nan
    )
    field = Field2D(
        r=raw_field.r,
        z=raw_field.z,
        values=psi_norm,
        value_label="Normalized Poloidal Flux",
        contour_levels=options.get("contour_levels", np.linspace(0.0, 1.0, 16)),
        overlays=raw_field.overlays,
        title="Normalized Poloidal Flux",
    )
    time_value = _get(ods, f"equilibrium.time_slice.{time_slice}.time")
    if time_value is None:
        times = _array(ods, "equilibrium.time")
        time_value = (
            times[time_slice]
            if times is not None and time_slice < times.size
            else np.nan
        )
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    time_text = (
        f", t={float(time_value) * 1e3:.2f} ms" if np.isfinite(time_value) else ""
    )
    def scalar_summary(family: str, label: str, scale: float, unit: str) -> str:
        base = f"{root}.constraints.{family}"
        measured = float(_get(ods, f"{base}.measured", np.nan)) * scale
        reconstructed = float(_get(ods, f"{base}.reconstructed", np.nan)) * scale
        if not (np.isfinite(measured) and np.isfinite(reconstructed)):
            return f"{label}: unavailable"
        error = 100.0 * abs(reconstructed - measured) / abs(measured) if measured else np.nan
        return (
            f"{label}: measured {measured:.4g} {unit}, reconstructed "
            f"{reconstructed:.4g} {unit}, error {error:.2f}%"
        )

    scalar_text = "\n".join(
        (
            scalar_summary("ip", "Ip", 1e-3, "kA"),
            scalar_summary("diamagnetic_flux", "Diamagnetic flux", 1e3, "mWb"),
        )
    )
    title = options.get(
        "title", f"EFIT verification — shot {pulse}{time_text}\n{scalar_text}"
    )
    panels.append(field)
    return Panels(models=tuple(panels), ncols=2, share_x=False, suptitle=title)


# ---------------------------------------------------------------------------
# One equilibrium slice from one figure
# ---------------------------------------------------------------------------


def _usable_slices(ods: Any) -> list[int]:
    """Slices a summary may stand on.

    A finite time, a stored 2-D psi, and a reconstruction the solver did not
    disown: IMAS stores that verdict per slice in ``equilibrium.code.
    output_flag`` ("negative values mean the result shall not be used").
    The flag is read where present and never computed here.
    """
    flags = _array(ods, "equilibrium.code.output_flag")
    usable = []
    for index, _ in _constraint_slices(ods):
        if _array(ods, f"equilibrium.time_slice.{index}.profiles_2d.0.psi") is None:
            continue
        if flags is not None and index < flags.size and np.isfinite(flags[index]) and flags[index] < 0:
            continue
        usable.append(index)
    return usable


def representative_slice(ods: Any) -> tuple[int, str]:
    """The slice that best stands for the discharge, and why.

    Among the usable slices, the one with the largest stored plasma volume: a
    fully developed plasma is more interpretable than whatever sits in the
    middle of the array.  When no slice stores a volume -- true of every
    packaged sample -- the middle usable slice is taken (the later of the two
    middles when their count is even), and the reason says so.
    Deterministic: volume ties go to the earlier slice.
    """
    usable = _usable_slices(ods)
    if not usable:
        raise ValueError(
            "no usable equilibrium slice: none stores both a time and a 2-D psi"
        )
    volumes = []
    for index in usable:
        raw = _get(ods, f"equilibrium.time_slice.{index}.global_quantities.volume")
        try:
            volumes.append(float(np.asarray(raw, dtype=float).ravel()[0]) if raw is not None else np.nan)
        except (IndexError, TypeError, ValueError):
            volumes.append(np.nan)
    volumes_array = np.asarray(volumes, dtype=float)
    if np.isfinite(volumes_array).any():
        best = int(np.nanargmax(volumes_array))
        return usable[best], "largest plasma volume"
    return usable[len(usable) // 2], "middle usable slice (no volume stored)"


def resolve_time_slice(
    ods: Any, *, time: float | None = None, time_slice: int | None = None
) -> tuple[int, float, str]:
    """``(index, stored time, reason)`` of the slice a request resolves to.

    ``time_slice`` names a stored slice directly; ``time`` snaps to the
    nearest usable slice, and the returned time is that slice's own -- never
    an interpolated state presented as a reconstruction; neither given, the
    representative slice.
    """
    if time is not None and time_slice is not None:
        raise ValueError("pass either time= or time_slice=, not both")
    usable = _usable_slices(ods)
    if time_slice is not None:
        if float(time_slice) != int(time_slice):
            raise ValueError(
                f"time_slice={time_slice!r} is not a slice index; pass time= for a time in seconds"
            )
        index = int(time_slice)
        total = _count(ods, "equilibrium.time_slice")
        if not 0 <= index < total:
            raise ValueError(f"time_slice={index} is outside the {total} stored slices")
        reason = "requested slice"
    elif time is not None:
        if not usable:
            raise ValueError("no usable equilibrium slice to resolve time= against")
        times = np.asarray(
            [float(_get(ods, f"equilibrium.time_slice.{i}.time")) for i in usable], dtype=float
        )
        nearest = int(np.argmin(np.abs(times - float(time))))
        index = usable[nearest]
        reason = f"nearest stored slice to t = {float(time) * 1e3:.2f} ms"
        if not times.min() <= float(time) <= times.max():
            warnings.warn(
                f"time={float(time):g} s lies outside the stored equilibrium slices "
                f"({times.min():g}-{times.max():g} s); drawing the nearest, slice {index}. "
                "Times are in seconds.",
                UserWarning,
                stacklevel=3,
            )
    else:
        index, reason = representative_slice(ods)
    stored = _get(ods, f"equilibrium.time_slice.{index}.time")
    time_value = float(np.asarray(stored, dtype=float).ravel()[0]) if stored is not None else np.nan
    return index, time_value, reason


def time_axis_of(name: str) -> str:
    """What ``time=`` selects in plot ``name``: ``""``, :data:`OWN_TIME` or a container.

    ``""`` means the plot has no instant to choose -- a time history, a
    machine drawing -- and ``time=`` is refused rather than accepted and
    ignored.  A container (``equilibrium.time_slice``) is the array of
    structures ``time_slice=`` indexes; an IDS time base
    (``thomson_scattering.time``) is the sample axis it indexes on a
    channel-indexed profile.  A composite takes ``time=`` when a member does.
    """
    recipe = RECIPES.get(name)
    if isinstance(recipe, CallableRecipe):
        return recipe.time_axis
    if isinstance(recipe, ChannelProfileRecipe):
        return OWN_TIME
    if isinstance(recipe, ProfileRecipe):
        if recipe.index == "channel":
            return f"{recipe.y_path.split('.', 1)[0]}.time"
        return recipe.slice_container or "equilibrium.time_slice"
    if isinstance(recipe, FieldRecipe):
        return _container_of(recipe.value_path) if "{i}" in recipe.value_path else ""
    if isinstance(recipe, GeometryRecipe):
        sliced = [layer[3] for layer in recipe.layers if layer[3] == "equilibrium.time_slice"]
        return sliced[0] if sliced else ""
    if isinstance(recipe, PanelRecipe):
        return OWN_TIME if any(time_axis_of(member) for member in recipe.members) else ""
    return ""


def no_time_option_message(name: str) -> str:
    """The refusal of time= by a plot that draws no single instant."""
    return (
        f"{name!r} takes no time=: it draws no single instant "
        "(use time_range= to window a time history)"
    )


def takes_time_range(name: str) -> bool:
    """Whether plot ``name`` windows a time history to ``time_range=``.

    ``time_range=`` is honoured or refused, never accepted and ignored (cold
    review 0.8.0 delta-absorb-2 F2, the rule ``time=`` follows).  A line plot
    takes it on its time abscissa (and refuses it when drawn against another,
    see :func:`_build_line_series`); a spectrogram and a power spectrum trim
    their signal to it; a computed view declares it (``CallableRecipe.windowed``);
    a composite takes it when a member does.  A profile, a 2-D map and a
    machine drawing have no time history to window.
    """
    recipe = RECIPES.get(name)
    if isinstance(recipe, (LineRecipe, SpectrogramRecipe, PowerSpectrumRecipe)):
        return True
    if isinstance(recipe, CallableRecipe):
        return recipe.windowed
    if isinstance(recipe, PanelRecipe):
        return any(takes_time_range(member) for member in recipe.members)
    return False


def no_time_range_option_message(name: str) -> str:
    """The refusal of time_range= by a plot that draws no time history."""
    return (
        f"{name!r} takes no time_range=: nothing it draws is windowed to a time "
        "interval (a plot of one instant takes time= or time_slice= instead)"
    )


def slice_times(ods: Any, axis: str) -> np.ndarray:
    """The stored time of every element ``time_slice=`` can name on ``axis``.

    An array of structures is read element by element (``<axis>.{i}.time``),
    falling back to the IDS time base where an element stores none; a path
    ending in ``.time`` is that time base itself.  NaN marks an element with
    no time anywhere.
    """
    if axis.endswith(".time"):
        stored = _get(ods, axis)
        return np.asarray([] if stored is None else stored, dtype=float).ravel()
    total = _count(ods, axis)
    base = _get(ods, f"{axis.split('.', 1)[0]}.time")
    base = np.asarray([] if base is None else base, dtype=float).ravel()
    times = np.full(total, np.nan, dtype=float)
    for index in range(total):
        stored = _get(ods, f"{axis}.{index}.time")
        try:
            times[index] = float(np.asarray(stored, dtype=float).ravel()[0])
        except (IndexError, TypeError, ValueError):
            if index < base.size:
                times[index] = base[index]
    return times


def resolve_slice_option(
    ods: Any, axis: str, *, time: float | None, time_slice: Any = None, name: str = ""
) -> int:
    """The ``time_slice`` index a ``time=`` in seconds names on ``axis``: the nearest BY TIME.

    This is the one place a generic builder's slice is chosen from a time, so
    ``time=0.325`` and the ``time_slice=`` of the slice stored at 0.325 s build
    the same model.  ``time_slice=`` passed beside it is accepted only when it
    names that same slice.  On the equilibrium the candidates are the usable
    slices, as in :func:`resolve_time_slice`.
    """
    times = slice_times(ods, axis)
    candidates = np.flatnonzero(np.isfinite(times))
    if axis == "equilibrium.time_slice":
        usable = [i for i in _usable_slices(ods) if i < times.size and np.isfinite(times[i])]
        if usable:
            candidates = np.asarray(usable, dtype=int)
    if candidates.size == 0:
        raise ValueError(
            f"{name or 'this plot'}: time= cannot be resolved, {axis} stores no time; "
            "pass time_slice= instead"
        )
    wanted = float(time)
    chosen = times[candidates]
    index = int(candidates[int(np.argmin(np.abs(chosen - wanted)))])
    if not chosen.min() <= wanted <= chosen.max():
        warnings.warn(
            f"time={wanted:g} s lies outside the stored {axis} times "
            f"({chosen.min():g}-{chosen.max():g} s); drawing the nearest, slice {index}. "
            "Times are in seconds.",
            UserWarning,
            stacklevel=3,
        )
    if time_slice is not None and int(time_slice) != index:
        raise ValueError(
            f"{name or 'this plot'}: time={wanted:g} s is slice {index} of {axis} "
            f"(t = {times[index]:g} s) but time_slice={time_slice!r} was passed too; pass one of them"
        )
    return index


def _resolve_time_option(
    name: str, entries: Sequence[tuple[str, Any]], options: dict[str, Any]
) -> dict[str, Any]:
    """``options`` with a ``time=`` turned into the ``time_slice=`` the builders read."""
    axis = time_axis_of(name)
    if not axis:
        raise ValueError(no_time_option_message(name))
    if axis == OWN_TIME:
        return options
    resolved = {
        str(label): resolve_slice_option(
            ods, axis, time=options["time"], time_slice=options.get("time_slice"), name=name
        )
        for label, ods in entries
        if _count(ods, axis) or axis.endswith(".time")
    }
    if not resolved:
        raise ValueError(f"{name!r}: time= cannot be resolved, no entry stores {axis}")
    if len(set(resolved.values())) > 1:
        raise ValueError(
            f"{name!r}: time={float(options['time']):g} s is a different slice in each entry "
            f"({', '.join(f'{k}: {v}' for k, v in resolved.items())}) and one figure takes one "
            "time_slice=; draw the entries separately"
        )
    remaining = {key: value for key, value in options.items() if key != "time"}
    remaining["time_slice"] = next(iter(resolved.values()))
    return remaining


def resolve_time_sample(times: Any, time: float | None) -> tuple[int, float, str]:
    """``(index, stored time, reason)`` of the sample a ``time=`` resolves to.

    The signal counterpart of :func:`resolve_time_slice`: ``time`` snaps to
    the nearest stored sample and the returned time is that sample's own;
    ``None`` takes the middle sample.  A time outside the stored range warns
    and takes the nearest end.
    """
    axis = np.asarray(times, dtype=float).ravel()
    if axis.size == 0 or not np.all(np.isfinite(axis)):
        raise ValueError("a time axis with finite samples is needed to resolve time=")
    if time is None:
        index = int(axis.size // 2)
        return index, float(axis[index]), "middle sample"
    value = float(time)
    if not np.isfinite(value):
        raise ValueError(f"time must be a finite number of seconds; got {time!r}")
    index = int(np.argmin(np.abs(axis - value)))
    if not axis.min() <= value <= axis.max():
        warnings.warn(
            f"time={value:g} s lies outside the stored samples ({axis.min():g}-{axis.max():g} s); "
            f"drawing the nearest, sample {index}. Times are in seconds.",
            UserWarning,
            stacklevel=3,
        )
    return index, float(axis[index]), f"nearest sample to t = {value * 1e3:.2f} ms"


#: Global quantities a slice summary states, in order: label, IMAS leaf,
#: canonical unit ("" for dimensionless), display subject.  A dimensionless
#: row whose label is a beta names its taxonomy quantity in
#: :data:`_SLICE_DIMENSIONLESS`, so it is shown as its time plot shows it.
_SLICE_GLOBAL_QUANTITIES: tuple[tuple[str, str, str], ...] = (
    ("Ip", "ip", "A"),
    ("beta_p", "beta_pol", ""),
    ("beta_N", "beta_normal", ""),
    ("li_3", "li_3", ""),
    ("q_axis", "q_axis", ""),
    ("q_95", "q_95", ""),
    # "psi": the stored flux convention, resolved once per slice.
    ("psi_axis", "psi_axis", "psi"),
    ("psi_boundary", "psi_boundary", "psi"),
    ("R_axis", "magnetic_axis.r", "m"),
    ("Z_axis", "magnetic_axis.z", "m"),
    ("B_tor at axis", "magnetic_axis.b_field_tor", "T"),
    ("volume", "volume", "m^3"),
    ("area", "area", "m^2"),
    ("W_mhd", "energy_mhd", "J"),
)

#: Slice-summary labels that are a beta, and the taxonomy quantity whose
#: display convention they follow.
_SLICE_DIMENSIONLESS: dict[str, str] = {"beta_p": "beta_p", "beta_N": "beta_n"}


def _global_scalar(ods: Any, index: int, leaf: str) -> float:
    """One slice's stored global quantity as a float, ``nan`` when absent."""
    raw = _get(ods, f"equilibrium.time_slice.{index}.global_quantities.{leaf}")
    try:
        return float(np.asarray(raw, dtype=float).ravel()[0]) if raw is not None else np.nan
    except (IndexError, TypeError, ValueError):
        return np.nan


def slice_global_cells(
    ods: Any, index: int, derived: Any = None, *, flux_display: Any = None
) -> list[tuple[str, Any]]:
    """``(label, TableCell)`` per global quantity of one slice, unformatted.

    A quantity the slice stores is read from ``ods``; one it does not store is
    read from ``derived`` -- the private copy on which
    ``vaft.omas.update_equilibrium_derived_profiles`` has run;
    neither leaves the cell empty.  Each cell keeps the stored value and the
    unit and display subject the policy converts it by, so the slice
    overview's text panel and the table/text views format the
    same values the same way.  The poloidal flux rows carry the stored flux
    convention, resolved once per slice, and ``flux_display``'s
    unit when the caller chose one.
    """
    from vaft.plot.display import QUANTITIES
    from vaft.plot.models import TableCell

    cells: list[tuple[str, Any]] = []
    for label, leaf, unit in _SLICE_GLOBAL_QUANTITIES:
        value = _global_scalar(ods, index, leaf)
        dimensionless = _SLICE_DIMENSIONLESS.get(label)
        if not np.isfinite(value) and derived is not None:
            value = _global_scalar(derived, index, leaf)
        if not np.isfinite(value):
            cells.append((label, TableCell(None)))
            continue
        if unit == "psi":
            if flux_display is None:
                flux_display = _flux_display(ods, index)
            quantity = QUANTITIES.get(flux_display.quantity)
            if quantity is not None:
                stored = quantity.canonical_unit
            else:  # pragma: no cover - a flux display always names a flux quantity
                from .convention import psi_convention

                stored = psi_convention(ods, index)
            cell = TableCell(value, unit=stored, subject="equilibrium", display_unit=flux_display.unit)
        elif unit or dimensionless:
            cell = TableCell(value, unit=unit, subject="equilibrium", quantity=dimensionless or "")
        else:
            cell = TableCell(value)
        cells.append((label, cell))
    return cells


def _slice_global_lines(
    ods: Any, index: int, derived: Any = None, *, flux_display: Any = None
) -> list[str]:
    """Formatted global-quantity lines for one slice, per the display policy.

    The values are :func:`slice_global_cells`, written by the table renderer's
    own formatter; "not stored" is left for what is neither stored nor
    derivable.
    """
    from vaft.plot.renderers.tables import format_quantity

    cells = slice_global_cells(ods, index, derived, flux_display=flux_display)
    width = max(len(label) for label, _ in cells)
    lines = []
    for label, cell in cells:
        text, unit = format_quantity(cell)
        if text is None:
            lines.append(f"{label:<{width}}  not stored")
        else:
            lines.append(f"{label:<{width}}  {text} {unit}".rstrip())
    return lines


def _build_equilibrium_slice_overview(ods: Any, **options: Any) -> Panels:
    """Understand one equilibrium slice from one figure.

    Poloidal flux with the LCFS, axis and wall; pressure and q against the
    normalised flux; and the slice's global quantities as text.  The slice is
    the representative one unless ``time=`` (snapped to a stored slice) or
    ``time_slice=`` says otherwise; the title states which slice was drawn
    and why, so a reader never mistakes it for an interpolation.
    """
    index, time_value, reason = resolve_time_slice(
        ods, time=options.get("time"), time_slice=options.get("time_slice")
    )
    # An interactive caller selects slices by index and says why in its own
    # words ("selected"); a direct time_slice= stays "requested slice".
    reason = options.get("_slice_reason") or reason
    total = _count(ods, "equilibrium.time_slice")
    entries = [("", ods)]
    # The map is drawn in the requested psi style (flux surfaces by default),
    # in the display unit the text panel uses, with the axis marked.
    # The stored flux convention is resolved once and handed to both the map
    # and the text panel, so the two cannot disagree.
    from .convention import psi_convention

    convention = psi_convention(ods, index)
    units = options.get("units")
    field = _build_field_2d(
        ods, RECIPES["equilibrium_field_psi"], time_slice=index,
        units=units, _convention=convention,
        # A slice summary draws the plasma and the vessel it sits in, not the
        # machine: the coils belong to the standalone map, where there is room
        # for them.
        overlay=("wall", "boundary", "axis"),
        **({"style": options["style"]} if options.get("style") else {}),
    )
    field = dataclasses.replace(field, title="Poloidal flux")
    flux_display = field.display
    # Column 2: the profiles that describe the plasma -- pressure, safety
    # factor, flux-surface-averaged toroidal current density.  Column 3: what
    # the solver actually fitted -- the two Grad-Shafranov source terms p' and
    # FF' whose combination is that current density -- and the slice's global
    # quantities.  An EFIT g-file stores no j_tor; it is derived for this
    # slice on a private copy (the caller's ODS is never written), and the
    # panel says so.  A profile that is neither stored nor derivable is
    # omitted and its column re-stacks to fill the height.
    derived, derived_entries = _derived_profiles_for(ods, index)
    columns: list[list[Any]] = []
    for column in _OVERVIEW_COLUMNS:
        panels: list[Any] = []
        for member in column:
            if member is _GLOBAL_QUANTITIES:
                # The text panel reads the derived copy too; the representative-
                # slice choice above read the caller's ODS, so a derived volume
                # never changes which slice was picked or the title's reason.
                panels.append(TextPanel(
                    lines=tuple(_slice_global_lines(ods, index, derived, flux_display=flux_display)),
                    title="Global quantities",
                ))
                continue
            profile = _overview_profile(
                member, ods, entries, derived, derived_entries, index, options.get("coordinate")
            )
            if profile is not None:
                panels.append(profile)
        columns.append(panels)
    nrows, ncols, spans = _overview_spans([len(panels) for panels in columns])
    models = [field, *(panel for panels in columns for panel in panels)]
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    shot = f" #{pulse}" if pulse not in (None, "") else ""
    time_text = f"t = {time_value * 1e3:.2f} ms" if np.isfinite(time_value) else "time not stored"
    suptitle = options.get(
        "title",
        f"Equilibrium slice{shot} — {time_text} (slice {index + 1} of {total}, {reason})",
    )
    return Panels(
        models=tuple(models), nrows=nrows, ncols=ncols, share_x=False, suptitle=suptitle, spans=spans,
    )


def _overview_profile(
    member: str, ods: Any, entries, derived: Any, derived_entries, index: int, coordinate: str | None = None
):
    """One 1-D member of the slice overview, stored first, else derived, else ``None``."""
    source, source_entries = (ods, entries)
    if not entry_supports(ods, member) and derived is not None and entry_supports(derived, member):
        source, source_entries = (derived, derived_entries)
    if not entry_supports(source, member):
        return None
    try:
        profile = _build_profile_1d(
            source_entries, RECIPES[member], _plot_name=member, _panel_member=True, time_slice=index,
            **({"coordinate": coordinate} if coordinate else {}),
        )
    except ValueError:
        return None
    if not profile.series:
        return None
    if source is derived:
        profile = dataclasses.replace(profile, title=f"{profile.title} (derived)")
    return profile


def _overview_spans(column_counts: Sequence[int]) -> tuple[int, int, tuple[tuple[int, int, int, int], ...]]:
    """``(nrows, ncols, spans)`` of a slice overview whose columns hold ``column_counts`` panels.

    The flux map takes the full height of the first column; every other
    column stacks its panels to the same height, so a column with two panels
    shows them half-height each rather than leaving a blank cell.  The grid
    rows are the least common multiple of the counts; a column with nothing
    to show is dropped.
    """
    import math

    counts = [int(count) for count in column_counts if count]
    nrows = math.lcm(*counts) if counts else 1
    spans: list[tuple[int, int, int, int]] = [(0, 0, nrows, 1)]
    column = 1
    for count in counts:
        rowspan = nrows // count
        spans.extend((k * rowspan, column, rowspan, 1) for k in range(count))
        column += 1
    return nrows, column, tuple(spans)


def _derived_profiles_for(ods: Any, index: int) -> tuple[Any, list]:
    """A private copy of the equilibrium with the derivable profiles of one slice.

    ``vaft.omas.update_equilibrium_derived_profiles`` fills what an EFIT
    export omits (j_tor, volume, the gm* averages) from what it stores.  It
    runs on an isolated copy so the caller's object comes back as it was;
    ``(None, [])`` when nothing could be derived.
    """
    try:
        from vaft.omas import update_equilibrium_derived_profiles

        private = _isolated_copy(ods, ("equilibrium", "wall"))
        update_equilibrium_derived_profiles(private, time_slice=index)
    except Exception:  # noqa: BLE001 - a failed derivation leaves a placeholder, not an error
        return None, []
    try:
        # The midplane radii have their own writer (one leaf, one writer);
        # a slice without a boundary outline simply goes without them.
        from vaft.omas import update_equilibrium_profiles_1d_radial_coordinates

        update_equilibrium_profiles_1d_radial_coordinates(private, time_slice=index)
    except Exception:  # noqa: BLE001
        pass
    return private, [("", private)]


#: The text panel's place in the overview columns.
_GLOBAL_QUANTITIES = "global_quantities"

#: The columns of the slice overview after the flux map, top to bottom: the
#: plasma profiles, then the fitted source terms with the global quantities.
_OVERVIEW_COLUMNS: tuple[tuple[str, ...], ...] = (
    ("equilibrium_profile_pressure", "equilibrium_profile_q", "equilibrium_profile_j_tor"),
    ("equilibrium_profile_pprime", "equilibrium_profile_ffprime", _GLOBAL_QUANTITIES),
)


RECIPES["mirnov_spatial_phase"] = CallableRecipe(
    builder=_build_mirnov_spatial_phase,
    description="Measured toroidal phase per fluctuation band at one time, with the fitted n lines.",
    available=_mirnov_phase_available,
    reads=("magnetics.b_field_pol_probe.{i}.position.phi", "magnetics.b_field_pol_probe.{i}.position.r", "magnetics.b_field_pol_probe.{i}.position.z", "magnetics.b_field_pol_probe.{i}.voltage.data", "magnetics.b_field_pol_probe.{i}.voltage.time", "magnetics.time"),
    backend=NEUTRAL,
)

RECIPES["equilibrium_overview"] = CallableRecipe(
    builder=_build_equilibrium_slice_overview,
    description="One equilibrium slice from one figure: psi, profiles, global quantities.",
    reads=("equilibrium", "wall", "tf.r0", "equilibrium.code.output_flag", "equilibrium.ids_properties.cocos", *_EFIT_CONSTRAINT_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.update_equilibrium_derived_profiles writes derived profiles into a private copy of equilibrium/wall (_isolated_copy)',
)

RECIPES["equilibrium_overview_verification"] = CallableRecipe(
    builder=_build_equilibrium_verification,
    description="EFIT measured/reconstructed constraints and poloidal-flux map.",
    reads=(*_EFIT_CONSTRAINT_READS, "equilibrium.ids_properties.cocos", "equilibrium.time_slice.{i}.boundary.outline.r", "equilibrium.time_slice.{i}.boundary.outline.z", "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r", "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z", "equilibrium.time_slice.{i}.global_quantities.psi_axis", "equilibrium.time_slice.{i}.global_quantities.psi_boundary", "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1", "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2", "equilibrium.time_slice.{i}.profiles_2d.0.psi", *_WALL_LIMITER_READS),
    backend=NEUTRAL,
)


# ---------------------------------------------------------------------------
# EFIT submitted constraints and reconstruction residuals
# ---------------------------------------------------------------------------

#: Marker style per channel state, shared by the submitted and residual views so
#: a dead channel looks the same in both.
_STATE_STYLE = {
    "enabled": {"color": "state:enabled", "marker": "o", "linestyle": "none"},
    "disabled": {"color": "state:disabled", "marker": "x", "linestyle": "none"},
    "missing": {"color": "state:missing", "marker": "s", "linestyle": "none",
                "markerfacecolor": "none"},
}


def _require_slices(ods: Any) -> int:
    count = _count(ods, "equilibrium.time_slice")
    if count == 0:
        raise ValueError(
            "equilibrium ODS carries no time slices; EFIT produced no accepted "
            "reconstruction for this shot"
        )
    return count


def _state_series(
    table: ConstraintTable,
    values: np.ndarray,
    errors: np.ndarray | None = None,
) -> list[Series]:
    """One trace per channel state, so the dead channels are visible, not absent.

    ``errors`` is masked through exactly the same channel selection as ``values``
    -- a channel dropped for a non-finite value must drop its error bar with it,
    or every later bar lands on the wrong channel.
    """
    series = []
    for state in CONSTRAINT_STATES:
        mask = table.mask(state)
        if not mask.any():
            continue
        y = values[mask]
        finite = np.isfinite(y)
        yerr = None
        if errors is not None and state == "enabled":
            selected = errors[mask][finite]
            if selected.size and np.all(np.isfinite(selected)):
                yerr = selected
        series.append(
            Series(
                x=table.index[mask][finite],
                y=y[finite],
                yerr=yerr,
                label=f"{state} ({int(mask.sum())})",
                style=dict(_STATE_STYLE[state]),
            )
        )
    return series


def _build_equilibrium_constraints(ods: Any, **options: Any) -> Panels:
    """What was submitted to EFIT, before anything is inferred from its answer."""
    _require_slices(ods)
    time_slice = int(options.get("time_slice", 0))
    times = _slice_times(ods)
    panels: list[Any] = []
    for family, title, unit, scale, is_array in _CONSTRAINT_FAMILIES:
        table = _constraint_table(
            ods, time_slice=time_slice, family=family, is_array=is_array, scale=scale
        )
        series = _state_series(table, table.measured, errors=table.uncertainty)
        if not series:
            continue
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="Constraint index",
                y_label=title,
                y_unit=unit,
                title=f"{title} submitted ({table.count('enabled')}/{len(table.state)} fitted)",
            )
        )

    # The scalar constraints across every slice: also the "which time slices did
    # EFIT actually run" view, since the x positions are equilibrium.time.
    for family, title, unit, scale in (
        ("ip", "Plasma current", "kA", 1e-3),
        ("diamagnetic_flux", "Diamagnetic flux", "mWb", 1e3),
    ):
        values = np.array(
            [
                _scalar(
                    _get(ods, f"equilibrium.time_slice.{index}.constraints.{family}.measured"),
                    scale,
                )
                for index in range(times.size)
            ],
            dtype=float,
        )
        if not np.isfinite(values).any():
            continue
        panels.append(
            LineSeries(
                series=(
                    Series(x=times, y=values, label="submitted",
                           style={"marker": "o", "linestyle": "-"}),
                ),
                x_label="time",
                x_unit="s",
                y_label=title,
                y_unit=unit,
                title=f"{title} at the {times.size} selected slice(s)",
            )
        )
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=False,
        suptitle=_efit_suptitle(ods, "EFIT submitted constraints", times, time_slice),
    )


def _efit_suptitle(ods: Any, headline: str, times: np.ndarray, time_slice: int | None) -> str:
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    detail = ""
    if time_slice is not None and 0 <= time_slice < times.size:
        detail = f", slice {time_slice} at t={times[time_slice] * 1e3:.2f} ms"
    return f"{headline} — shot {pulse}{detail}"


def _build_equilibrium_constraint_coverage(ods: Any, **options: Any) -> Panels:
    """How the fitted channel set changes across the reconstructed slices."""
    count = _require_slices(ods)
    times = _slice_times(ods)
    panels: list[Any] = []
    for family, title, _unit, _scale, is_array in _CONSTRAINT_FAMILIES:
        counts = {state: [] for state in CONSTRAINT_STATES}
        for index in range(count):
            table = _constraint_table(
                ods, time_slice=index, family=family, is_array=is_array
            )
            for state in CONSTRAINT_STATES:
                counts[state].append(table.count(state))
        series = tuple(
            Series(
                x=times,
                y=np.asarray(counts[state], dtype=float),
                label=state,
                style={"marker": ".", "color": _STATE_STYLE[state]["color"]},
            )
            for state in CONSTRAINT_STATES
            if any(counts[state])
        )
        if not series:
            continue
        panels.append(
            LineSeries(
                series=series,
                x_label="time",
                x_unit="s",
                y_label="channels",
                title=f"{title}: channel coverage",
            )
        )
    if not panels:
        raise ValueError("no constraint family carries channels to report coverage for")
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=True,
        suptitle=_efit_suptitle(ods, "EFIT constraint coverage", times, None),
    )


def _build_equilibrium_residuals(ods: Any, **options: Any) -> Panels:
    """Reconstruction residuals by diagnostic family, beside convergence."""
    count = _require_slices(ods)
    time_slice = int(options.get("time_slice", 0))
    times = _slice_times(ods)
    panels: list[Any] = []
    rms_series: list[Series] = []
    exact_families: list[str] = []

    from vaft.omas.efit_quality import classify_fit_role

    for family, title, unit, scale, is_array in _CONSTRAINT_FAMILIES:
        table = _constraint_table(
            ods, time_slice=time_slice, family=family, is_array=is_array, scale=scale
        )
        if not len(table.state):
            continue  # a family this reconstruction does not carry
        role = classify_fit_role(ods, table, time_slice=time_slice)
        series = _state_series(table, table.residual)
        if series:
            suffix = (
                " — prescribed, not fitted"
                if role == "prescribed"
                else ": measured − reconstructed"
            )
            panels.append(
                LineSeries(
                    series=tuple(series),
                    x_label="Constraint index",
                    y_label=f"{title} residual",
                    y_unit=unit,
                    title=f"{title}{suffix}",
                )
            )
        if role == "prescribed":
            exact_families.append(title)
            continue
        values = []
        for index in range(count):
            slice_table = _constraint_table(
                ods, time_slice=index, family=family, is_array=is_array, scale=scale
            )
            fitted = _fitted_mask(slice_table)
            values.append(rms(slice_table.residual[fitted]))
        array = np.asarray(values, dtype=float)
        finite = array[np.isfinite(array)]
        if finite.size and np.all(finite == 0.0):
            # Defensive: a fitted family whose residual happens to vanish. A log
            # axis cannot show zero and a flat line says nothing, so name it.
            if title not in exact_families:
                exact_families.append(title)
        elif finite.size:
            rms_series.append(
                Series(x=times, y=array, label=f"{title} [{unit}]", style={"marker": "."})
            )

    if rms_series:
        exact_text = (
            f"; {', '.join(exact_families)} fitted exactly" if exact_families else ""
        )
        panels.append(
            LineSeries(
                series=tuple(rms_series),
                x_label="time",
                x_unit="s",
                y_label="fitted-channel residual RMS",
                log_y=True,
                title=f"Residual RMS by family, display units{exact_text}",
            )
        )

    # Convergence is context for the residuals, never a substitute for them.
    for path, title, unit in (
        # Stored under the IMAS name of a Grad-Shafranov deviation, but what
        # EFIT writes there is its last Picard step's flux increment.
        ("convergence.grad_shafranov_deviation_value", "EFIT iteration increment (cerror)", ""),
        ("convergence.iterations_n", "Iterations", ""),
    ):
        values = np.array(
            [
                _scalar(_get(ods, f"equilibrium.time_slice.{index}.{path}"))
                for index in range(count)
            ],
            dtype=float,
        )
        if not np.isfinite(values).any():
            continue
        panels.append(
            LineSeries(
                series=(Series(x=times, y=values, label=title, style={"marker": "."}),),
                x_label="time",
                x_unit="s",
                y_label=title,
                y_unit=unit,
                title=title,
            )
        )
    if not panels:
        raise ValueError("equilibrium ODS carries no reconstructed constraints")
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=False,
        suptitle=_efit_suptitle(ods, "EFIT reconstruction residuals", times, time_slice),
    )


def _build_equilibrium_fit_quality(ods: Any, **options: Any) -> Panels:
    """Is this fit statistically acceptable against EFIT's own uncertainties?"""
    from vaft.omas.efit_quality import CONSTRAINT_FAMILIES as FAMILIES, efit_quality_metrics

    count = _require_slices(ods)
    time_slice = int(options.get("time_slice", 0))
    times = _slice_times(ods)
    metrics = efit_quality_metrics(ods)
    fits = [entry["fit"] for entry in metrics["slices"]]
    panels: list[Any] = []

    # Reduced chi-square against the value a fit consistent with its assigned
    # uncertainties would produce.
    reduced = np.array([fit["chi_squared_reduced"] for fit in fits], dtype=float)
    if np.isfinite(reduced).any():
        panels.append(
            LineSeries(
                series=(
                    Series(x=times, y=reduced, label="reduced χ²", style={"marker": "."}),
                    Series(
                        x=times,
                        y=np.ones_like(times),
                        label="χ²/ν = 1",
                        style={"linestyle": "--", "color": "emphasis:low", "lw": 1.0},
                    ),
                ),
                x_label="time",
                x_unit="s",
                y_label="χ² / ν",
                log_y=bool(np.nanmax(reduced) / max(np.nanmin(reduced[reduced > 0]), 1e-12) > 50)
                if np.any(reduced > 0)
                else False,
                title=(
                    f"Reduced χ² (ν={fits[time_slice]['degrees_of_freedom']:.0f}"
                    f" = {fits[time_slice]['degrees_of_freedom_inputs']['num_input_data']:.0f}"
                    f" − {fits[time_slice]['degrees_of_freedom_inputs']['num_fit_variables']:.0f}"
                    f" − {fits[time_slice]['degrees_of_freedom_inputs']['num_hard_constraints']:.0f})"
                ),
            )
        )

    # Which diagnostic actually determines the solution.
    share_names = sorted({name for fit in fits for name in fit["chi_squared_share"]})
    share_series = []
    for name in share_names:
        values = np.array(
            [fit["chi_squared_share"].get(name, np.nan) for fit in fits], dtype=float
        )
        if np.isfinite(values).any():
            share_series.append(Series(x=times, y=values, label=name, style={"marker": "."}))
    if share_series:
        dominant = max(
            fits[time_slice]["chi_squared_share"].items(),
            key=lambda item: item[1] if np.isfinite(item[1]) else -1,
            default=("", float("nan")),
        )
        panels.append(
            LineSeries(
                series=tuple(share_series),
                x_label="time",
                x_unit="s",
                y_label="share of total χ²",
                y_limits=(-0.05, 1.05),
                title=f"χ² share by family — {dominant[0]} dominates ({dominant[1]:.3f})",
            )
        )

    # Normalized residuals at the selected slice: the per-channel view, in units
    # of the uncertainty EFIT itself assigned.
    for family, title, _unit, _scale, is_array in FAMILIES:
        entry = fits[time_slice]["families"].get(family)
        if entry is None:
            continue
        table = _constraint_table(
            ods, time_slice=time_slice, family=family, is_array=is_array
        )
        if entry["fit_role"] == "prescribed":
            panels.append(
                LineSeries(
                    series=(
                        Series(
                            x=table.index,
                            y=np.zeros_like(table.index),
                            label="prescribed exactly",
                            style=dict(_STATE_STYLE["enabled"]),
                        ),
                    ),
                    x_label="Constraint index",
                    y_label="z",
                    title=f"{title}: prescribed, not fitted",
                )
            )
            continue
        from vaft.omas.efit_quality import normalized_residuals, sigma_unit_factor

        k, _spread = sigma_unit_factor(table)
        z = normalized_residuals(table, k)
        series = _state_series(table, z)
        # Two-point spans, so the bands read as lines rather than as a cloud of
        # markers competing with the residuals themselves.
        span = np.array([table.index.min(), table.index.max()], dtype=float)
        for level, style in ((2.0, ":"), (3.0, "--")):
            for sign in (1.0, -1.0):
                series.append(
                    Series(
                        x=span,
                        y=np.full(2, sign * level),
                        label=f"±{level:g}σ" if sign > 0 else "",
                        style={"linestyle": style, "color": "emphasis:lower", "lw": 0.9},
                    )
                )
        bias = entry.get("z_bias", float("nan"))
        se = entry.get("z_bias_standard_error", float("nan"))
        flag = " (significant)" if entry.get("z_bias_significant") else ""
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="Constraint index",
                y_label="z = (m − r)·w / k",
                title=(
                    f"{title}: z RMS {entry.get('z_rms', float('nan')):.3g}, "
                    f"bias {bias:+.3g} ± {se:.3g}{flag}, "
                    f"max |z| {entry.get('z_abs_max', float('nan')):.3g}"
                ),
            )
        )

    if not panels:
        raise ValueError("equilibrium ODS carries no fitted constraints to assess")
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=False,
        suptitle=_efit_suptitle(ods, "EFIT fit quality", times, time_slice),
    )


def _build_equilibrium_convergence(ods: Any, **options: Any) -> Panels:
    """Did the solve reach what it was asked to reach, and is it self-consistent?"""
    from vaft.omas.efit_quality import efit_quality_metrics

    _require_slices(ods)
    times = _slice_times(ods)
    metrics = efit_quality_metrics(ods)
    blocks = [entry["convergence"] for entry in metrics["slices"]]
    panels: list[Any] = []

    final = np.array([block["error"]["final_error"] for block in blocks], dtype=float)
    exit_tolerance = np.array(
        [block["error"]["exit_tolerance"] for block in blocks], dtype=float
    )
    acceptance = np.array(
        [block["error"]["acceptance_tolerance"] for block in blocks], dtype=float
    )
    if np.isfinite(final).any():
        # Two different thresholds, and EFIT applies only the second one when it
        # decides whether to accept the slice.
        series = [Series(x=times, y=final, label="terror (final GS error)",
                         style={"marker": "."})]
        inert = blocks[0]["error"].get("exit_tolerance_effective") is False
        if np.isfinite(exit_tolerance).any():
            series.append(
                Series(
                    x=times,
                    y=exit_tolerance,
                    label=(
                        "error (inert: nxiter=1, iconvr=2)"
                        if inert
                        else "iteration exit tolerance (error)"
                    ),
                    style={
                        "linestyle": ":" if inert else "--",
                        "color": "emphasis:faint" if inert else "emphasis:low",
                        "lw": 1.0,
                    },
                )
            )
        if np.isfinite(acceptance).any():
            name = blocks[0]["error"]["acceptance_tolerance_name"]
            source = blocks[0]["error"]["acceptance_tolerance_source"]
            series.append(
                Series(x=times, y=acceptance,
                       label=f"acceptance threshold ({name}, {source})",
                       style={"linestyle": "-.", "color": "emphasis:alert", "lw": 1.0})
            )
        # For iconvr=2 the statistic with content is how the solve terminated,
        # not the ratio against a tolerance the solver never consults.
        stopped = sum(
            1 for block in blocks
            if block["iterations"]["stopped_on_criterion"]
        )
        capped = sum(1 for block in blocks if block["iterations"]["hit_cap"])
        if inert:
            headline = (
                f"{stopped}/{len(blocks)} stopped on the iconvr=2 criterion"
                + (f", {capped} exhausted iterations" if capped else "")
            )
        else:
            reached = sum(
                1 for block in blocks if block["error"]["reached_exit_tolerance"]
            )
            headline = f"{reached}/{len(blocks)} reached the exit tolerance"
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="time",
                x_unit="s",
                y_label="normalized GS error",
                log_y=True,
                title=f"{blocks[0]['error']['final_error_source']}: {headline}",
            )
        )

    iterations = np.array([block["iterations"]["iterations"] for block in blocks], dtype=float)
    caps = np.array([block["iterations"]["iteration_cap"] for block in blocks], dtype=float)
    if np.isfinite(iterations).any():
        series = [Series(x=times, y=iterations, label="iterations", style={"marker": "."})]
        if np.isfinite(caps).any():
            series.append(
                Series(x=times, y=caps, label="cap",
                       style={"linestyle": "--", "color": "emphasis:low", "lw": 1.0})
            )
        hit = sum(1 for block in blocks if block["iterations"]["hit_cap"])
        # With NXITER > 1 the cumulative count cannot always say whether the cap
        # was reached (hit_cap is None; efit_quality.iteration_cap_reached).
        undecided = sum(1 for block in blocks if block["iterations"]["hit_cap"] is None)
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="time", x_unit="s", y_label="iterations (cumulative)",
                title=f"Iterations against cap — {hit} slice(s) hit it"
                + (f", {undecided} undetermined" if undecided else ""),
            )
        )

    histories = [block["history"] for block in blocks if block["history"]["available"]]
    if histories:
        raw = [
            _array(ods, f"equilibrium.code.parameters.time_slice.{index}"
                        ".meqdsk.variables.cerror.data")
            for index in range(times.size)
        ]
        series = tuple(
            Series(
                x=np.arange(values.size, dtype=float),
                y=values,
                label=f"t={times[index] * 1e3:.1f} ms",
            )
            for index, values in enumerate(raw)
            if values is not None and values.size > 1
        )
        if series:
            panels.append(
                LineSeries(
                    series=series,
                    x_label="iteration",
                    y_label="Grad-Shafranov error",
                    log_y=True,
                    title="Convergence history per slice",
                )
            )
    elif panels:
        # Only worth a panel alongside real content -- appending it
        # unconditionally would mean this figure could never report that it has
        # nothing to show, which is the failure the stage contract relies on.
        panels.append(
            LineSeries(
                series=(
                    Series(x=times, y=np.full(times.size, np.nan), label="unavailable"),
                ),
                x_label="time", x_unit="s", y_label="Grad-Shafranov error",
                title="Convergence history: no m-file cerror was mapped",
            )
        )

    spread = np.array(
        [block["self_consistency"].get("ip_relative_spread", np.nan) for block in blocks],
        dtype=float,
    )
    axis_offset = np.array(
        [block["self_consistency"].get("psi_axis_grid_offset", np.nan)
         for block in blocks],
        dtype=float,
    )
    not_extremum = sum(
        1 for block in blocks
        if block["self_consistency"].get("magnetic_axis_is_local_extremum") is False
    )
    consistency = []
    if np.isfinite(spread).any():
        consistency.append(
            Series(x=times, y=spread, label="Ip relative spread", style={"marker": "."})
        )
    if np.isfinite(axis_offset).any():
        consistency.append(
            Series(x=times, y=axis_offset, label="ψ axis vs flux map",
                   style={"marker": "."})
        )
    if consistency:
        panels.append(
            LineSeries(
                series=tuple(consistency),
                x_label="time", x_unit="s", y_label="relative difference",
                log_y=True,
                title=(
                    "EFIT outputs against each other"
                    + (f" — {not_extremum} slice(s) axis not stationary" if not_extremum else "")
                ),
            )
        )

    verdicts = [block["verdict"] for block in blocks]
    known = [v for v in verdicts if v["accepted"] is not None]
    if known:
        margin = np.array(
            [block["error"]["chi_squared_margin"] for block in blocks], dtype=float
        )
        series = [
            Series(
                x=times,
                y=np.array(
                    [1.0 if v["accepted"] else 0.0 if v["accepted"] is not None
                     else np.nan for v in verdicts],
                    dtype=float,
                ),
                label="accepted (a-file jflag/lflag)",
                style={"marker": "o", "linestyle": "none"},
            )
        ]
        if np.isfinite(margin).any():
            series.append(
                Series(x=times, y=margin,
                       label=f"χ² / {blocks[0]['error']['chi_squared_limit_name']}",
                       style={"marker": "."})
            )
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="time", x_unit="s", y_label="accepted / χ² margin",
                y_limits=(-0.2, 1.2),
                title=(
                    f"EFIT acceptance — {sum(1 for v in known if v['accepted'])}/{len(known)}"
                    f" accepted; χ² ≤ {blocks[0]['error']['chi_squared_limit_name']}"
                    " is a stopping precondition, not a margin"
                ),
            )
        )

    if not panels:
        raise ValueError("equilibrium ODS carries no convergence information")
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=False,
        suptitle=_efit_suptitle(ods, "EFIT numerical convergence", times, None),
    )


RECIPES["equilibrium_overview_fit_quality"] = CallableRecipe(
    builder=_build_equilibrium_fit_quality,
    description="Reduced chi-square, per-family chi-square share and normalized residuals.",
    reads=_EFIT_QUALITY_READS,
    backend=NEUTRAL,
)
RECIPES["equilibrium_overview_convergence"] = CallableRecipe(
    builder=_build_equilibrium_convergence,
    description="Grad-Shafranov error against tolerance, iterations, and self-consistency.",
    reads=_EFIT_QUALITY_READS,
    backend=NEUTRAL,
)


RECIPES["equilibrium_overview_constraints"] = CallableRecipe(
    builder=_build_equilibrium_constraints,
    description="Magnetic constraints submitted to EFIT, by family and channel state.",
    reads=_EFIT_CONSTRAINT_READS,
    backend=NEUTRAL,
)
RECIPES["equilibrium_overview_constraint_coverage"] = CallableRecipe(
    builder=_build_equilibrium_constraint_coverage,
    description="Enabled, disabled and missing constraint channels across slices.",
    reads=_EFIT_CONSTRAINT_READS,
    backend=NEUTRAL,
)
RECIPES["equilibrium_overview_residuals"] = CallableRecipe(
    builder=_build_equilibrium_residuals,
    description="Measured-minus-reconstructed residuals by family, beside convergence.",
    reads=_EFIT_CONSTRAINT_READS,
    backend=NEUTRAL,
)


def _build_equilibrium_constraint_weights(ods: Any, **options: Any) -> Panels:
    """What each constraint family weighed in the fit, channel by channel.

    One row per family the slice carries.  Left: the uncertainty the
    diagnostic stored (``measured_error_upper``) beside the one EFIT actually
    fitted against, ``sigma_eff = k / weight`` with ``k`` recovered from EFIT's
    own chi-square (:func:`vaft.omas.efit_quality.sigma_unit_factor`); where the
    two differ, the weights -- not the diagnostic -- set the fit.  Middle: the
    stored weight.  Right: the normalized residual ``z = (m - r) weight / k``
    against the +-2 sigma band.
    """
    from vaft.omas.efit_quality import normalized_residuals, sigma_unit_factor

    _require_slices(ods)
    time_slice = int(options.get("time_slice", 0))
    times = _slice_times(ods)
    columns = []
    for family, title, unit, scale, is_array in _CONSTRAINT_FAMILIES:
        table = _constraint_table(ods, time_slice=time_slice, family=family, is_array=is_array, scale=scale)
        if not len(table.state) or not table.mask("enabled").any():
            continue
        k, spread = sigma_unit_factor(table)
        enabled = table.mask("enabled")
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma_eff = np.where(table.weight > 0, k / table.weight, np.nan)
        z = normalized_residuals(table, k)
        x = table.index[enabled]
        sigma_series = [
            Series(x=x, y=table.uncertainty[enabled], label="stored σ (measured_error_upper)",
                   style={"marker": "o", "linestyle": "none", "color": "role:measured"}),
        ]
        if np.isfinite(sigma_eff[enabled]).any():
            sigma_series.append(Series(
                x=x, y=sigma_eff[enabled], label="fitted σ_eff = k / weight",
                style={"marker": "s", "linestyle": "none", "markerfacecolor": "none",
                       "color": "role:reconstructed"},
            ))
        positive = np.concatenate([series.y[np.isfinite(series.y) & (series.y > 0)] for series in sigma_series])
        ratio = np.nanmedian(sigma_eff[enabled] / table.uncertainty[enabled]) if np.isfinite(sigma_eff[enabled]).any() else np.nan
        ratio_text = f": median σ_eff/σ = {ratio:.2g}" if np.isfinite(ratio) else ": k not recoverable"
        top = LineSeries(
            series=tuple(sigma_series), x_label="Constraint index", y_label="σ", y_unit=unit,
            log_y=bool(positive.size and positive.max() / max(positive.min(), 1e-300) > 30),
            title=f"{title}{ratio_text}",
        )
        middle = LineSeries(
            series=(Series(x=x, y=table.weight[enabled], label="weight",
                           style={"marker": "o", "linestyle": "none", "color": "state:enabled"}),),
            x_label="Constraint index", y_label="weight",
            title=f"weight: {int(enabled.sum())} fitted, k={k:.3g}",
        )
        span = np.array([x.min(), x.max()], dtype=float) if x.size else np.array([0.0, 1.0])
        z_series = [Series(x=x, y=z[enabled], label="z = (m − r)·w / k",
                           style={"marker": "o", "linestyle": "none", "color": "state:enabled"})]
        for sign in (1.0, -1.0):
            z_series.append(Series(x=span, y=np.full(2, 2.0 * sign), label="±2σ" if sign > 0 else "",
                                   style={"linestyle": ":", "color": "emphasis:lower", "lw": 0.9}))
        bottom = LineSeries(
            series=tuple(z_series), x_label="Constraint index", y_label="z",
            title=f"z = (m − r)·w/k: rms {rms(z[enabled]):.2g}",
        )
        columns.append((top, middle, bottom))
    if not columns:
        raise ValueError("no constraint family on this slice carries enabled channels")
    models = tuple(model for column in columns for model in column)
    return Panels(
        models=models,
        nrows=len(columns),
        ncols=3,
        share_x=False,
        suptitle=_efit_suptitle(ods, "EFIT constraint weights", times, time_slice),
    )


RECIPES["equilibrium_overview_constraint_weights"] = CallableRecipe(
    builder=_build_equilibrium_constraint_weights,
    description="Per family: stored and fitted uncertainty, weight, and normalized residual.",
    reads=_EFIT_CONSTRAINT_READS,
    backend=NEUTRAL,
)


def _scan_factor(label: str) -> float | None:
    try:
        return float(label)
    except (TypeError, ValueError):
        return None


def _normalized_psi(
    ods: Any, root: str, psi: np.ndarray, *, profile_psi: np.ndarray | None = None
) -> np.ndarray | None:
    """psi_N of ``psi`` on slice ``root``, or None when the slice defines none.

    The axis and boundary come from ``global_quantities``.  Without them, the
    ends of ``profile_psi`` (the slice's ``profiles_1d.psi``, which runs axis
    to boundary) stand in -- never the ends of ``psi`` itself, which for a set
    of constraint points are just the first and last point.
    """
    axis = _finite_scalar(_get(ods, f"{root}.global_quantities.psi_axis"))
    edge = _finite_scalar(_get(ods, f"{root}.global_quantities.psi_boundary"))
    if axis is None or edge is None or axis == edge:
        reference = None if profile_psi is None else np.asarray(profile_psi, float).reshape(-1)
        if (
            reference is None or reference.size < 2
            or not np.isfinite(reference[[0, -1]]).all() or reference[0] == reference[-1]
        ):
            return None
        axis, edge = float(reference[0]), float(reference[-1])
    return (psi - axis) / (edge - axis)


def _build_pressure_weight_scan(entries: Sequence[tuple[str, Any]], **options: Any) -> Panels:
    """Equilibria reconstructed with the pressure constraint weighted differently.

    Each entry is one reconstruction of the same instant, labelled by the
    factor its kinetic-pressure weight was multiplied by (a dict
    ``{0.1: ods, 1.0: ods, 10.0: ods}`` is labelled by its keys).  Drawn: the
    pressure against psi_N with the kinetic pressure points it was asked to
    match, the safety factor, and beta_p, l_i and the chi-square (total and the
    pressure family's) against the factor, with the same numbers as a table.
    """
    from vaft.omas.efit_quality import constraint_table, fit_quality_metrics

    time_slice = int(options.get("time_slice", 0))
    rows = []
    for position, (label, ods) in enumerate(entries):
        count = _require_slices(ods)
        if not 0 <= time_slice < count:
            raise ValueError(f"time_slice={time_slice} is outside the {count} slices of entry {label!r}")
        root = f"equilibrium.time_slice.{time_slice}"
        psi = _array(ods, f"{root}.profiles_1d.psi")
        if psi is None:
            raise ValueError(f"entry {label!r} carries no profiles_1d.psi on slice {time_slice}")
        psi_n = _normalized_psi(ods, root, psi, profile_psi=psi)
        try:
            metrics = fit_quality_metrics(ods, time_slice=time_slice)
        except Exception:  # noqa: BLE001 -- a scan entry without constraints still draws its profiles
            metrics = {"chi_squared_total": np.nan, "chi_squared_reduced": np.nan, "families": {}}
        pressure_family = metrics["families"].get("pressure") or {}
        rows.append({
            "position": position, "label": str(label), "factor": _scan_factor(label), "ods": ods,
            "psi_n": psi_n, "pressure": _array(ods, f"{root}.profiles_1d.pressure"),
            "q": _array(ods, f"{root}.profiles_1d.q"),
            "beta_p": _finite_scalar(_get(ods, f"{root}.global_quantities.beta_pol")),
            "li": _finite_scalar(_get(ods, f"{root}.global_quantities.li_3")),
            "chi2": float(metrics.get("chi_squared_total", np.nan)),
            "chi2_reduced": float(metrics.get("chi_squared_reduced", np.nan)),
            "chi2_pressure": float(pressure_family.get("chi_squared_sum", np.nan)),
            "table": constraint_table(ods, time_slice=time_slice, family="pressure"),
            "root": root, "psi": psi,
        })
    numeric = all(row["factor"] is not None for row in rows)
    if numeric:
        rows.sort(key=lambda row: row["factor"])

    def name(row):
        return f"×{row['factor']:g}" if numeric else row["label"]

    pressure_series, q_series = [], []
    for serial, row in enumerate(rows):
        colour = palette(serial)
        if row["psi_n"] is not None and row["pressure"] is not None and row["pressure"].size == row["psi_n"].size:
            pressure_series.append(Series(x=row["psi_n"], y=row["pressure"] * 1e-3,
                                          label=f"weight {name(row)}", style={"color": colour}))
        if row["psi_n"] is not None and row["q"] is not None and row["q"].size == row["psi_n"].size:
            q_series.append(Series(x=row["psi_n"], y=row["q"], label=f"weight {name(row)}",
                                   style={"color": colour}))
    # The kinetic points every reconstruction was asked to match: the same data
    # in each entry, so drawn once, from the first that carries them.
    for row in rows:
        table = row["table"]
        if not len(table.state):
            continue
        base = f"{row['root']}.constraints.pressure"
        psi_points = np.array([
            _scalar(_get(row["ods"], f"{base}.{index}.position.psi")) for index in range(len(table.state))
        ])
        # Only points that carry position.psi go on the psi_N axis: rho_tor_norm
        # is a different coordinate (rho**2 is not psi_N), so a point without
        # psi is dropped rather than placed at a guess.
        x_points = (
            _normalized_psi(row["ods"], row["root"], psi_points, profile_psi=row["psi"])
            if np.isfinite(psi_points).any() else None
        )
        if x_points is not None and np.isfinite(x_points).any():
            enabled = table.mask("enabled") & np.isfinite(x_points)
            errors = table.uncertainty[enabled] * 1e-3
            pressure_series.append(Series(
                x=x_points[enabled], y=table.measured[enabled] * 1e-3,
                yerr=errors if np.all(np.isfinite(errors)) else None,
                label="kinetic pressure constraint",
                style={"marker": "o", "linestyle": "none", "color": "role:measured"},
            ))
        break
    panels: list[Any] = []
    if pressure_series:
        panels.append(LineSeries(series=tuple(pressure_series), x_label="ψ_N", y_label="p", y_unit="kPa",
                                 title="Pressure against the kinetic constraint"))
    if q_series:
        panels.append(LineSeries(series=tuple(q_series), x_label="ψ_N", y_label="q",
                                 title="Safety factor"))
    x = np.array([row["factor"] if numeric else row["position"] for row in rows], dtype=float)
    logarithmic = numeric and bool(np.all(x > 0)) and x.max() / x.min() >= 10.0
    if logarithmic:
        x = np.log10(x)
    x_label = "log10 pressure-weight factor" if logarithmic else (
        "pressure-weight factor" if numeric else "entry"
    )
    for key, heading in (("beta_p", "β_p"), ("li", "l_i"), ("chi2", "χ² total"), ("chi2_pressure", "χ² pressure")):
        y = np.array([np.nan if row[key] is None else row[key] for row in rows], dtype=float)
        if not np.isfinite(y).any():
            continue
        panels.append(LineSeries(
            series=(Series(x=x, y=y, label=heading, style={"marker": "o", "color": "emphasis:strong"}),),
            x_label=x_label, y_label=heading,
            log_y=key.startswith("chi2") and bool(np.nanmin(y) > 0 and np.nanmax(y) / np.nanmin(y) > 30),
            title=f"{heading} against the pressure weight",
        ))
    lines = ["weight   β_p      l_i      χ²        χ²/ν      χ²_p"]
    for row in rows:
        def fmt(value, spec):
            return format(value, spec) if value is not None and np.isfinite(value) else "—"
        lines.append(
            f"{name(row):<8} {fmt(row['beta_p'], '.3f'):<8} {fmt(row['li'], '.3f'):<8} "
            f"{fmt(row['chi2'], '.3g'):<9} {fmt(row['chi2_reduced'], '.3g'):<9} {fmt(row['chi2_pressure'], '.3g')}"
        )
    panels.append(TextPanel(lines=tuple(lines), title="Scan summary"))
    shot = _entry_shot(entries[:1]) if entries else None
    return Panels(
        models=tuple(panels),
        ncols=2,
        share_x=False,
        suptitle=options.get("title") or (
            f"Pressure-constraint weight scan, slice {time_slice}" + (f" — shot {shot}" if shot else "")
        ),
    )


RECIPES["equilibrium_overview_pressure_weight_scan"] = CallableRecipe(
    builder=_build_pressure_weight_scan,
    description="Reconstructions of one instant with the pressure constraint weighted differently: "
                "p(psi_N), q(psi_N), and beta_p, l_i, chi-square against the weight factor.",
    reads=(
        *_EFIT_QUALITY_READS,
        "equilibrium.time_slice.{i}.profiles_1d.psi", "equilibrium.time_slice.{i}.profiles_1d.pressure",
        "equilibrium.time_slice.{i}.profiles_1d.q", "equilibrium.time_slice.{i}.global_quantities.beta_pol",
        "equilibrium.time_slice.{i}.global_quantities.li_3", "dataset_description.data_entry.pulse",
        # The auxquantities counts live inside the code.parameters tree, which
        # _EFIT_QUALITY_READS declares as its DD leaf `equilibrium.code.parameters`.
    ),
    backend=NEUTRAL,
    multi_entry=True,
)



# ---------------------------------------------------------------------------
# Linear MHD stability
# ---------------------------------------------------------------------------

def _build_mhd_linear_energy_perturbed(ods: Any, **options: Any) -> LineSeries:
    """Perturbed potential energy against time, one trace per toroidal mode.

    ``toroidal_mode`` is an IMAS array of structures whose position is not the
    mode number -- only ``n_tor`` is -- so the traces are pivoted by ``n_tor``
    rather than by array index.
    """
    count = _count(ods, "mhd_linear.time_slice")
    if count == 0:
        raise ValueError("mhd_linear ODS carries no time slices")
    times = _array(ods, "mhd_linear.time")
    if times is None or times.size < count:
        times = np.arange(count, dtype=float)
    times = np.asarray(times[:count], dtype=float)

    by_mode: dict[int, dict[int, float]] = {}
    for index in range(count):
        root = f"mhd_linear.time_slice.{index}.toroidal_mode"
        for position in range(_count(ods, root)):
            n_tor = _get(ods, f"{root}.{position}.n_tor")
            energy = _get(ods, f"{root}.{position}.energy_perturbed")
            if n_tor is None or energy is None:
                continue
            value = _scalar(energy)
            if not np.isfinite(value):
                continue
            by_mode.setdefault(int(n_tor), {})[index] = value
    if not by_mode:
        raise ValueError(
            "mhd_linear ODS carries no perturbed-energy values; only DCON writes "
            "energy_perturbed, and none was mapped for this shot"
        )

    series = []
    for n_tor in sorted(by_mode):
        samples = by_mode[n_tor]
        indexes = sorted(samples)
        series.append(
            Series(
                x=times[indexes],
                y=np.asarray([samples[index] for index in indexes], dtype=float),
                label=f"n={n_tor}",
                style={"marker": "."},
            )
        )
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    return LineSeries(
        series=tuple(series),
        x_label="time",
        x_unit="s",
        y_label="perturbed energy $\\delta W$",
        title=f"Linear MHD stability — shot {pulse} (negative is unstable)",
    )


def _build_ntms_delta_prime(ods: Any, **options: Any) -> LineSeries:
    """Classical tearing index against time, one trace per rational surface.

    An `ntms.mode` entry is a rational *surface* -- an ``(m_pol, n_tor)`` pair
    the solver located in the equilibrium -- not a requested toroidal mode. So
    the traces are pivoted by the pair: several surfaces share one ``n_tor``,
    and collapsing them would average together physically distinct tearing
    layers.

    How many surfaces exist is itself a result, so the set can differ between
    time slices. A surface is drawn at the times it was found and simply absent
    at the others, rather than padded with a value the solver never produced.
    """
    count = _count(ods, "ntms.time_slice")
    if count == 0:
        raise ValueError("ODS carries no ntms time slices")
    times = _array(ods, "ntms.time")
    if times is None or times.size < count:
        times = np.arange(count, dtype=float)
    times = np.asarray(times[:count], dtype=float)

    by_surface: dict[tuple[int, int], dict[int, float]] = {}
    for index in range(count):
        root = f"ntms.time_slice.{index}.mode"
        for position in range(_count(ods, root)):
            base = f"{root}.{position}"
            n_tor = _get(ods, f"{base}.n_tor")
            m_pol = _get(ods, f"{base}.m_pol")
            if n_tor is None or m_pol is None:
                continue
            # Selected by name, not by position: `deltaw` is an array of
            # contributions and a future one must not be read as the classical
            # index just because it was appended first.
            value = None
            for slot in range(_count(ods, f"{base}.deltaw")):
                if _get(ods, f"{base}.deltaw.{slot}.name") == "classical":
                    value = _get(ods, f"{base}.deltaw.{slot}.value")
                    break
            if value is None:
                continue
            scalar = _scalar(value)
            if not np.isfinite(scalar):
                continue
            by_surface.setdefault((int(n_tor), int(m_pol)), {})[index] = scalar
    if not by_surface:
        raise ValueError(
            "ODS carries no classical tearing index; only RDCON and STRIDE write "
            "ntms deltaw, and none was mapped for this shot"
        )

    series = []
    for n_tor, m_pol in sorted(by_surface):
        samples = by_surface[(n_tor, m_pol)]
        indexes = sorted(samples)
        series.append(
            Series(
                x=times[indexes],
                y=np.asarray([samples[index] for index in indexes], dtype=float),
                label=f"m/n = {m_pol}/{n_tor}",
                style={"marker": "."},
            )
        )
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    return LineSeries(
        series=tuple(series),
        x_label="time",
        x_unit="s",
        y_label="tearing index $\\Delta'$",
        title=f"Classical tearing stability — shot {pulse} (positive is unstable)",
    )


RECIPES["ntms_time_delta_prime"] = CallableRecipe(
    builder=_build_ntms_delta_prime,
    description="Classical tearing index against time, per rational surface.",
    reads=("ntms.time", "ntms.time_slice.{i}.mode.{j}.n_tor", "ntms.time_slice.{i}.mode.{j}.m_pol", "ntms.time_slice.{i}.mode.{j}.deltaw.{k}.name", "ntms.time_slice.{i}.mode.{j}.deltaw.{k}.value"),
    backend=NEUTRAL,
)


def _build_ntms_overview_delta_prime(ods: Any, **options: Any) -> Panels:
    """Safety factor with its rational surfaces, and Delta-prime surface by surface.

    One time slice and one RDCON/STRIDE run (``solver``, ``n_tor``): the top
    panel is the solver's own ``q(psi_N)`` with every ``q = m/n`` surface it
    matched across marked on it, the bottom panel the classical (diagonal)
    tearing index of each of those surfaces at its ``psi_N``.  Both come from
    the solver's mapped record (:func:`vaft.machine_mapping.mhd_linear.extract_rdcon_stability`),
    so the surfaces of the two panels are the same surfaces by construction.

    The points are the diagonal; the bottom title names the **least-stable
    coupled mode** -- the eigenvalue of the full ``Delta'`` matrix with the
    largest real part, and the surface that dominates its eigenvector -- because
    the off-diagonal coupling can make that eigenvalue positive while every
    diagonal entry is negative.  Without a matrix the title falls back to the
    largest diagonal entry and says so.
    """
    from vaft.machine_mapping.mhd_linear import extract_rdcon_stability

    time_slice = int(options.pop("time_slice", 0))
    solver = options.pop("solver", None)
    n_tor = options.pop("n_tor", None)
    rows = [
        row
        for row in extract_rdcon_stability(ods)
        if row["time_slice"] == time_slice
        and (solver is None or row["solver"] == solver)
        and (n_tor is None or int(row["n_tor"]) == int(n_tor))
    ]
    if not rows:
        raise ValueError(
            "ODS carries no RDCON/STRIDE record for this selection "
            f"(time_slice={time_slice}, solver={solver!r}, n_tor={n_tor!r}); "
            "only the GPEC-suite mapping of a resistive run writes one"
        )
    if len(rows) > 1:
        names = ", ".join(f"{row['solver']} n={row['n_tor']}" for row in rows)
        raise ValueError(f"several resistive records match ({names}); choose one with solver= and n_tor=")
    [row] = rows
    surfaces = [s for s in row["surfaces"] if s.get("psi_n") is not None and s.get("delta_prime") is not None]
    if not surfaces:
        raise ValueError(f"{row['solver']} n={row['n_tor']} carries no rational surface with a Delta-prime")
    n_value = int(row["n_tor"])
    colors = [palette(index) for index in range(len(surfaces))]

    q_series = []
    if row.get("psi_n") is not None and row.get("q") is not None:
        q_series.append(Series(x=np.asarray(row["psi_n"], float), y=np.asarray(row["q"], float),
                               label=f"q ({row['solver']})", style={"color": "emphasis:strong"}))
    dp_series = [Series(x=np.array([0.0, 1.0]), y=np.zeros(2), label="$\\Delta' = 0$",
                        style={"color": "emphasis:faint", "linestyle": "--", "linewidth": 0.8})]
    for color, surface in zip(colors, surfaces):
        m_value = int(surface["m"])
        label = f"m/n = {m_value}/{n_value}"
        psi = float(surface["psi_n"])
        q_value = surface.get("q")
        if q_value is not None:
            q_series.append(Series(x=np.array([psi]), y=np.array([float(q_value)]), label="",
                                   style={"marker": "o", "color": color, "linestyle": "none"}))
        dp_series.append(Series(x=np.array([psi]), y=np.array([float(np.real(surface["delta_prime"]))]),
                                label=label, style={"marker": "o", "color": color, "linestyle": "none"}))
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    solver_name = str(row["solver"]).upper()
    matrix = row.get("delta_prime_matrix")
    m_values = [int(surface["m"]) for surface in row["surfaces"]]
    matrix = None if matrix is None else np.asarray(matrix, dtype=complex)
    if matrix is not None and matrix.ndim == 2 and matrix.shape == (len(m_values), len(m_values)) \
            and np.all(np.isfinite(matrix)):
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        k = int(np.argmax(eigenvalues.real))
        least = float(eigenvalues[k].real)
        m_least = m_values[int(np.argmax(np.abs(eigenvectors[:, k])))]
        what = "least-stable coupled mode: max Re eig($\\Delta'$)"
    else:
        diagonal = [float(np.real(surface["delta_prime"])) for surface in surfaces]
        k = int(np.argmax(diagonal))
        least, m_least = diagonal[k], int(surfaces[k]["m"])
        what = "largest diagonal $\\Delta'$ (no matrix)"
    verdict = "tearing drive" if least > 0 else "stable"
    top = LineSeries(series=tuple(q_series), x_label="$\\psi_N$", y_label="q",
                     title=f"Rational surfaces q = m/{n_value} matched by {solver_name}")
    bottom = LineSeries(series=tuple(dp_series), x_label="$\\psi_N$", y_label="Re $\\Delta'$ (diagonal)",
                        title=f"{what} = {least:+.3g} (dominant m/n = {m_least}/{n_value}): {verdict}")
    return Panels(models=(top, bottom), nrows=2, ncols=1, share_x=True,
                  suptitle=f"{solver_name} n={n_value} — shot {pulse}".rstrip(" —shot"))


RECIPES["ntms_overview_delta_prime"] = CallableRecipe(
    builder=_build_ntms_overview_delta_prime,
    description="Safety factor with matched rational surfaces, and the classical tearing index per surface.",
    reads=(
        "mhd_linear.code.parameters",
        "ntms.code.parameters",
        "ntms.time_slice.{i}.mode.{j}.n_tor",
        "ntms.time_slice.{i}.mode.{j}.m_pol",
        "ntms.time_slice.{i}.mode.{j}.deltaw.{k}.value",
        "dataset_description.data_entry.pulse",
    ),
    backend=OMAS_BOUND,
    reason="vaft.machine_mapping.mhd_linear.extract_rdcon_stability subscripts the ODS",
)


RECIPES["mhd_linear_time_energy_perturbed"] = CallableRecipe(
    builder=_build_mhd_linear_energy_perturbed,
    description="DCON perturbed potential energy against time, per toroidal mode.",
    reads=("mhd_linear.time", "mhd_linear.time_slice.{i}.toroidal_mode.{j}.n_tor", "mhd_linear.time_slice.{i}.toroidal_mode.{j}.energy_perturbed"),
    backend=NEUTRAL,
)


#: Solvers whose ``energy_perturbed`` is a *drive* energy -- a positive
#: magnitude of the response to an applied field -- rather than a signed
#: potential energy whose sign is the stability verdict.  The distinction
#: decides which end of the ranking is the interesting one, and it cannot be
#: read off the number: a stable DCON mode and a weakly driven GPEC mode are
#: both small and positive.
_DRIVE_ENERGY_SOLVERS = frozenset({"gpec"})
#: PEST3 matching codes: their mhd_linear blocks hold no eigenfunction or energy.
_MATCHING_SOLVERS = frozenset({"rdcon", "stride"})


def _mhd_linear_solver_names(ods: Any) -> dict[tuple[int | None, int], str]:
    """Which solver wrote each ``(time_slice, n_tor)`` block of ``code.parameters``.

    Read shape-agnostically for the reason :func:`_mhd_linear_radial_stride`
    documents: ``code.parameters`` reaches a reader either as the string the
    mapper wrote or as the tree OMAS decoded, and which one depends on the
    document.  A block with no ``time_slice`` attribute (DCON fragments before
    version 2) is keyed on ``None`` and matches any slice; since version 2
    DCON blocks carry ``time_slice`` too, so for a cell both DCON and GPEC wrote
    the later block in document order names the solver.  RDCON and STRIDE blocks
    (version 2) carry ``time_slice`` as well but write neither the
    eigenfunction nor ``energy_perturbed``, so they never name a cell.
    """
    parameters = _get(ods, "mhd_linear.code.parameters", "") or ""
    found: dict[tuple[int | None, int], str] = {}
    if isinstance(parameters, str):
        for attributes in re.findall(r"<solver\b([^>]*)>", parameters):
            named = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
            try:
                n_tor = int(named["n_tor"])
            except (KeyError, ValueError):
                continue
            name = str(named.get("name", "")).lower()
            if name in _MATCHING_SOLVERS:
                continue
            slice_index = (
                int(named["time_slice"]) if named.get("time_slice", "").strip().isdigit()
                else None
            )
            found[(slice_index, n_tor)] = name
        return found

    def _children(node: Any, tag: str) -> list[Any]:
        if not isinstance(node, Mapping) or tag not in node:
            return []
        value = node[tag]
        return list(value) if isinstance(value, (list, tuple)) else [value]

    for solver in _children(parameters, "solver"):
        if "@n_tor" not in solver:
            continue
        try:
            n_tor = int(_scalar(solver["@n_tor"]))
        except (TypeError, ValueError):
            continue
        name = str(_scalar(solver.get("@name", ""))).lower()
        if name in _MATCHING_SOLVERS:
            continue
        slice_index = (
            int(_scalar(solver["@time_slice"])) if "@time_slice" in solver else None
        )
        found[(slice_index, n_tor)] = name
    return found


def _mhd_linear_eigenfunction_cell(ods: Any, **options: Any) -> dict[str, Any]:
    """Locate the ``(time_slice, toroidal_mode)`` cell whose eigenfunction to draw.

    A profile is one radial curve set, but a shot carries one eigenfunction per
    time slice and toroidal mode.  ``time_slice`` and ``n_tor`` name one
    explicitly; without them the default picks the case a reader opens the
    figure to look at, and *which* case that is depends on what
    ``energy_perturbed`` means for the solver that wrote the cell.  For DCON
    and the resistive codes it is a signed potential energy, so the most
    negative cell is the least stable one.  For GPEC it is the positive
    energy of the response to an applied field
    (``gpec_control_output``'s energy attributes, summed), so the *largest*
    cell is the strongly driven one and the smallest is a mode the coils
    barely excite -- ranking those two the same way picks the dead mode.  The
    solver comes from the ``<solver name=...>`` block the mapper wrote beside
    the data; a cell with no block, and one with no perturbed energy, sorts
    last rather than being dropped, so a run that mapped an eigenfunction but
    no eigenvalue is still drawable.
    """
    count = _count(ods, "mhd_linear.time_slice")
    if count == 0:
        raise ValueError("mhd_linear ODS carries no time slices")
    requested_time = options.get("time_slice")
    requested_n_tor = options.get("n_tor")
    solvers = _mhd_linear_solver_names(ods)

    candidates: list[tuple[float, int, int, str, int]] = []
    for index in range(count):
        if requested_time is not None and index != int(requested_time):
            continue
        root = f"mhd_linear.time_slice.{index}.toroidal_mode"
        for position in range(_count(ods, root)):
            base = f"{root}.{position}"
            n_tor = _get(ods, f"{base}.n_tor")
            if n_tor is None:
                continue
            if requested_n_tor is not None and int(n_tor) != int(requested_n_tor):
                continue
            grid = _array(ods, f"{base}.plasma.grid.dim1")
            harmonics = _array(ods, f"{base}.plasma.grid.dim2")
            if grid is None or harmonics is None or grid.size == 0 or harmonics.size == 0:
                continue
            energy = _get(ods, f"{base}.energy_perturbed")
            value = _scalar(energy) if energy is not None else float("nan")
            solver = solvers.get((index, int(n_tor)), solvers.get((None, int(n_tor)), ""))
            rank = -value if solver in _DRIVE_ENERGY_SOLVERS else value
            if not np.isfinite(rank):
                rank = float("inf")
            candidates.append((rank, index, int(n_tor), base, position))
    if not candidates:
        raise ValueError(
            "mhd_linear ODS carries no eigenfunction: only DCON runs that also ran "
            "the companion `match` produce solutions.bin, and none was mapped here"
        )

    _rank, time_index, n_tor, base, _position = min(candidates, key=lambda item: item[:3])
    solver = solvers.get((time_index, n_tor), solvers.get((None, n_tor), ""))
    # The stored value, never the sort key: the key is negated for a drive
    # energy, and a title built from it would report a positive response
    # energy as a negative one.
    energy = _get(ods, f"{base}.energy_perturbed")
    energy = _scalar(energy) if energy is not None else float("nan")
    return {
        "base": base,
        "time_slice": time_index,
        "n_tor": n_tor,
        "solver": solver,
        "energy_perturbed": None if not np.isfinite(energy) else float(energy),
        "psi_n": np.asarray(_array(ods, f"{base}.plasma.grid.dim1"), dtype=float),
        "m": np.asarray(_array(ods, f"{base}.plasma.grid.dim2"), dtype=float),
        "m_pol_dominant": _get(ods, f"{base}.m_pol_dominant"),
    }


def _mhd_linear_energy_note(cell: Mapping[str, Any]) -> str:
    """How a cell's ``energy_perturbed`` should be named on a title.

    ``delta W`` is DCON's: a signed potential energy. GPEC's is the positive
    energy of the driven response, and writing it as ``delta W`` invites a
    reader to take its sign for a stability verdict it does not carry.
    """
    energy = cell.get("energy_perturbed")
    if energy is None:
        return ""
    if cell.get("solver") in _DRIVE_ENERGY_SOLVERS:
        return rf", $W_\mathrm{{drive}}$={energy:.3g} J"
    return rf", $\delta W$={energy:.3g}"


def _code_parameter_values(node: Any, name: str) -> list[Any]:
    """Every value stored under ``name`` anywhere in a decoded code-parameters tree.

    Attribute keys carry a leading ``@`` once OMAS has decoded the XML, and the
    nesting depth depends on how many fragments the document holds, so this
    walks rather than indexes a fixed path.
    """
    found: list[Any] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            if str(key).lstrip("@") == name:
                found.append(value)
            else:
                found.extend(_code_parameter_values(value, name))
    elif isinstance(node, (list, tuple)):
        for item in node:
            found.extend(_code_parameter_values(item, name))
    return found


def _mhd_linear_radial_stride(ods: Any) -> int | None:
    """The radial stride the mapper recorded, when every cell agrees on one.

    What reaches the IDS is a strided view of `solutions.bin`, so a reader who
    is not told that will mistake the drawn resolution for DCON's own.

    Read shape-agnostically because `code.parameters` is not always the string
    the mapper wrote: loading through IMAS decodes it into a `CodeParameters`
    tree (`load_omas_imas` is wrapped in omas's `codeparams_xml_load`), where no
    amount of regex over the repr will find the attribute. Whether that decode
    happens depends on the document -- omas raises internally on the repeated
    `<solver>` elements a multi-module shot produces and leaves the string
    alone -- so a reader that only handles one shape works by accident on some
    shots and silently drops the annotation on others.
    """
    parameters = _get(ods, "mhd_linear.code.parameters", "") or ""
    if isinstance(parameters, str):
        values: list[Any] = re.findall(r'radial_stride="(\d+)"', parameters)
    else:
        values = _code_parameter_values(parameters, "radial_stride")
    strides = {int(value) for value in values}
    return strides.pop() if len(strides) == 1 else None


def _build_mhd_linear_eigenfunction_profile(
    ods: Any, *, field: str, y_label: str, description: str, **options: Any
) -> Profile1D:
    """One trace per poloidal harmonic of a mapped eigenfunction quantity.

    Amplitudes are normalized to the peak across the drawn harmonics, and the
    axis label says so: DCON's eigenvector normalization is arbitrary
    (`match/ideal.f:318-325`), so an absolute axis would put a number on the
    figure that means nothing, while the shape and the relative harmonic
    content -- which the normalization cannot change -- are the physics.
    """
    cell = _mhd_linear_eigenfunction_cell(ods, **options)
    base = cell["base"]
    real = _array(ods, f"{base}.plasma.{field}.real")
    imaginary = _array(ods, f"{base}.plasma.{field}.imaginary")
    if real is None or imaginary is None:
        raise ValueError(
            f"mhd_linear ODS carries a grid but no {field} for "
            f"time slice {cell['time_slice']}, n={cell['n_tor']}"
        )
    amplitude = np.hypot(np.asarray(real, dtype=float), np.asarray(imaginary, dtype=float))
    psi_n, harmonics = cell["psi_n"], cell["m"]
    if amplitude.shape != (psi_n.size, harmonics.size):
        raise ValueError(
            f"{field} has shape {amplitude.shape}, but the declared (psi, m) grid is "
            f"{(psi_n.size, harmonics.size)}"
        )

    peaks = np.nanmax(np.where(np.isfinite(amplitude), amplitude, -np.inf), axis=0)
    if not np.isfinite(peaks).any() or float(np.nanmax(peaks)) <= 0.0:
        raise ValueError(f"mhd_linear ODS carries no finite {field} amplitude to plot")
    normalization = float(np.nanmax(peaks))

    order = [index for index in np.argsort(peaks)[::-1] if np.isfinite(peaks[index])]
    limit = int(options.get("max_harmonics", 12) or len(order))
    drawn = sorted(order[:limit], key=lambda index: harmonics[index])
    omitted = len(order) - len(drawn)

    series = tuple(
        Series(
            x=psi_n,
            y=amplitude[:, index] / normalization,
            label=f"m={int(harmonics[index])}",
        )
        for index in drawn
    )

    dominant = cell["m_pol_dominant"]
    title = f"{description} — n={cell['n_tor']}" + _mhd_linear_energy_note(cell)
    if dominant is not None:
        title += f", dominant m={int(_scalar(dominant))}"
    notes = []
    if omitted > 0:
        notes.append(f"{omitted} weaker harmonics omitted")
    stride = _mhd_linear_radial_stride(ods)
    if stride is not None and stride > 1:
        notes.append(f"every {stride}th radial sample")
    if notes:
        # A second line: on one line the notes pushed the title past a default
        # figure's width, and past half of it in the two-panel overview.
        title += f"\n({'; '.join(notes)})"

    return Profile1D(
        series=series,
        coordinate_label=r"$\psi_N$",
        y_label=y_label,
        title=title,
    )


def _build_mhd_linear_profile_displacement(ods: Any, **options: Any) -> Profile1D:
    return _build_mhd_linear_eigenfunction_profile(
        ods,
        field="displacement_perpendicular",
        y_label=r"$|\xi\cdot\nabla\psi|$ / peak",
        description="Displacement eigenfunction",
        **options,
    )


def _build_mhd_linear_profile_b_field_perturbed(ods: Any, **options: Any) -> Profile1D:
    return _build_mhd_linear_eigenfunction_profile(
        ods,
        field="b_field_perturbed.coordinate1",
        y_label=r"$|b_\psi|$ / peak",
        description="Normal perturbed field",
        **options,
    )


#: Attributes every ``<surface>`` of a GPEC run's ``code.parameters`` carries,
#: in every version of the mapper. Ordered as the derivation consumes them, and
#: *required*: a row missing one of these is not a usable surface.
#:
#: A row may carry more -- the vacuum resonant pair arrived later -- so neither
#: reader below filters on this list beyond requiring these five. The string
#: shape reads every attribute it finds; the decoded shape has to be told to,
#: which is the asymmetry `test_the_decoded_and_the_string_shapes_of_code_parameters_agree`
#: exists to catch, and did.
_SURFACE_FIELDS = ("psi_n", "q", "dq_dpsi_n", "area", "geometric_factor")


def _gpec_rational_surfaces(
    ods: Any, n_tor: int, time_slice: int | None = None
) -> tuple[float, list[dict[str, float]]]:
    """chi1 and the per-surface geometry one GPEC (time slice, mode) recorded.

    Read shape-agnostically for the reason _mhd_linear_radial_stride
    documents: code.parameters reaches a reader either as the string the
    mapper wrote or as a tree OMAS decoded, and which one depends on the
    document rather than on anything the caller controls. The string path
    takes the <solver> whose n_tor AND time_slice match: a
    multi-mode run holds one block per mode, a multi-time product one per
    slice, and their surfaces differ. Only a block that carries
    <rational_surfaces> is a candidate, so a DCON fragment for the same
    n does not shadow the GPEC one. A document written before the mapper
    recorded time_slice on the block is served while it is unambiguous
    (one such block for n) and refused otherwise, rather than paired by
    document order.
    """
    parameters = _get(ods, "mhd_linear.code.parameters", "") or ""
    if isinstance(parameters, str):
        tagged: list[str] = []
        untagged: list[str] = []
        for attributes, body in re.findall(r"<solver\b([^>]*)>(.*?)</solver>", parameters, re.S):
            named = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
            if "<rational_surfaces" not in body:
                continue
            try:
                if int(named.get("n_tor", "")) != int(n_tor):
                    continue
            except ValueError:
                continue
            if "time_slice" not in named:
                untagged.append(body)
            elif time_slice is None or int(named["time_slice"]) == int(time_slice):
                tagged.append(body)
        if tagged:
            # A slice mapped again appends a second block and overwrites the
            # field it describes, so the last one is the one that matches.
            body = tagged[-1]
        elif len(untagged) == 1:
            body = untagged[0]
        elif untagged:
            raise ValueError(
                f"mhd_linear.code.parameters holds {len(untagged)} GPEC blocks for n={n_tor} "
                "with no time_slice attribute, so the rational surfaces of "
                f"time_slice={time_slice} cannot be told apart; map the run again "
                "(the mapper now records the slice on each block)"
            )
        else:
            return float("nan"), []
        chi1 = re.search(r'<rational_surfaces\b[^>]*\bchi1="([^"]+)"', body)
        surfaces = [
            {name: float(value) for name, value in re.findall(r'(\w+)="([^"]+)"', row)}
            for row in re.findall(r"<surface\b([^/]*)/>", body)
        ]
        return (float(chi1.group(1)) if chi1 else float("nan")), surfaces

    # Decoded tree. `codeparams2dict` turns each element into a mapping whose
    # attribute keys carry a leading '@' and whose repeated children collapse
    # into a list -- and it only gets that far for documents it can decode at
    # all: a run with more than one rational surface, or more than one mode,
    # makes it raise internally and leave the string above. Both shapes are
    # real, so both are handled.
    def _children(node: Any, tag: str) -> list[Any]:
        if not isinstance(node, Mapping) or tag not in node:
            return []
        value = node[tag]
        return list(value) if isinstance(value, (list, tuple)) else [value]

    for solver in _children(parameters, "solver"):
        if int(_scalar(solver.get("@n_tor", -1))) != int(n_tor):
            continue
        if time_slice is not None and "@time_slice" in solver:
            if int(_scalar(solver["@time_slice"])) != int(time_slice):
                continue
        for block in _children(solver, "rational_surfaces"):
            # Every attribute, not a fixed list: the string shape above reads
            # whatever the row carries, and a reader that handles one shape
            # differently works by accident on some shots.
            surfaces = [
                {
                    name[1:]: float(_scalar(value))
                    for name, value in row.items()
                    if isinstance(name, str) and name.startswith("@")
                }
                for row in _children(block, "surface")
                if isinstance(row, Mapping)
                and all(f"@{name}" in row for name in _SURFACE_FIELDS)
            ]
            chi1 = block.get("@chi1")
            return (float(_scalar(chi1)) if chi1 is not None else float("nan")), surfaces
    return float("nan"), []


def _no_rational_geometry_message(ods: Any, n_tor: int, time_slice: int | None) -> str:
    """Why the rational-surface geometry is absent, as the mapper recorded it.

    A mapping that had no geometry to write records which GPEC output was
    missing in its place (``<resonant_geometry_unavailable>``); that is quoted.
    Otherwise -- a DCON-only product, or one mapped before the record existed --
    the message names everything the block needs rather than one guess.
    """
    head = f"mhd_linear ODS carries no rational-surface geometry for n={n_tor}"
    parameters = _get(ods, "mhd_linear.code.parameters", "") or ""
    recorded: list[dict[str, str]] = []
    if isinstance(parameters, str):
        for attributes, body in re.findall(r"<solver\b([^>]*)>(.*?)</solver>", parameters, re.S):
            named = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
            if named.get("n_tor") != str(int(n_tor)):
                continue
            if time_slice is not None and "time_slice" in named and named["time_slice"] != str(int(time_slice)):
                continue
            for marker in re.findall(r"<resonant_geometry_unavailable\b([^>]*)/>", body):
                recorded.append({k: unescape(v, {"&quot;": '"'}) for k, v in re.findall(r'(\w+)="([^"]*)"', marker)})
    elif isinstance(parameters, Mapping):
        solvers = parameters.get("solver", [])
        for solver in solvers if isinstance(solvers, (list, tuple)) else [solvers]:
            if not isinstance(solver, Mapping) or int(_scalar(solver.get("@n_tor", -1))) != int(n_tor):
                continue
            if time_slice is not None and "@time_slice" in solver:
                if int(_scalar(solver["@time_slice"])) != int(time_slice):
                    continue
            marker = solver.get("resonant_geometry_unavailable")
            if isinstance(marker, Mapping):
                # Prose attributes: `_scalar` would turn them into NaN.
                recorded.append({k[1:]: str(v) for k, v in marker.items() if str(k).startswith("@")})
    if recorded:
        last = recorded[-1]
        return f"{head}: the ideal-GPEC mapping wrote none because {last.get('reason', 'of a missing input')}"
    return (
        f"{head}. Only an ideal-GPEC mapping writes it, from the profile output's "
        "per-surface geometry and Phi_res/Delta and the control output's chi1; "
        "a DCON-only product has none"
    )


def _gpec_resonant_table(ods: Any, **options: Any) -> dict[str, Any]:
    """Derive one GPEC mode's resonant table from the mapped spectral field.

    The derivation runs **once**, here, and every renderer built on it reads
    the result: each surface costs a pair of one-sided cubic fits, and a
    figure should not pay for them again per trace.

    What the IDS carries is the perturbed flux on a ``(psi_n, m)`` grid plus
    the equilibrium geometry; :func:`vaft.process.perturbation.resonant_table`
    turns the jump across each rational surface into the resonance parameter,
    the resonant flux, its phase and the island width.
    Reproduces GPEC's own ``w_isl`` to about a per cent on the DIII-D
    reference.
    """
    from vaft.process.perturbation import resonant_table

    cell = _mhd_linear_eigenfunction_cell(ods, **options)
    n_tor = int(cell["n_tor"])
    chi1, surfaces = _gpec_rational_surfaces(ods, n_tor, int(cell["time_slice"]))
    if not surfaces:
        raise ValueError(_no_rational_geometry_message(ods, n_tor, int(cell["time_slice"])))
    if not np.isfinite(chi1) or chi1 == 0.0:
        raise ValueError(
            f"the recorded chi1 for n={n_tor} is {chi1!r}; the jump is scaled by "
            "it, so the table cannot be derived"
        )
    base = cell["base"]
    real = _array(ods, f"{base}.plasma.b_field_perturbed.coordinate1.real")
    imaginary = _array(ods, f"{base}.plasma.b_field_perturbed.coordinate1.imaginary")
    if real is None or imaginary is None:
        raise ValueError(f"mhd_linear ODS carries a grid but no perturbed flux for n={n_tor}")
    field = np.asarray(real, dtype=float) + 1j * np.asarray(imaginary, dtype=float)
    # The derivation itself is the process layer's (resonant_table); the view
    # reads the IDS and the recorded geometry around it.
    rows = resonant_table(cell["psi_n"], cell["m"], field, surfaces, chi1=chi1, n_tor=n_tor)
    if not rows:
        raise ValueError(
            f"none of the {len(surfaces)} rational surfaces recorded for n={n_tor} "
            "resonates at a harmonic the mapped band covers"
        )
    return {"cell": cell, "n_tor": n_tor, "chi1": chi1, "rows": rows}


#: What ``field=`` selects on the island separatrix figure, and where each one's
#: numbers come from.
#:
#: Required, with no default, because the two are different physical objects
#: drawn on the same axes and nothing in the figure would say which: on GPEC's
#: DIII-D example they differ by 20 % in width at ``q = 2``, a factor 2.1 at
#: ``q = 4``, and up to 3.1 rad in phase. A default would make a reader's answer
#: depend on a keyword they never typed.
ISLAND_FIELD_SOURCES: Mapping[str, str] = MappingProxyType({
    "total": (
        "the ideal response's own resonant flux, derived from the mapped "
        "spectral field (Jbgradpsi) through vaft.process.perturbation."
        "resonant_delta and the closed forms in vaft.formula.stability"
    ),
    "vacuum": (
        "GPEC's w_isl_v and Phi_res_v, read from the rational-surface block the "
        "mapper records: the applied coil field alone, which is the field a "
        "Poincare trace can follow, because an ideal response shields the "
        "resonant field the total harmonic is derived from"
    ),
})


def _gpec_vacuum_resonant_table(ods: Any, **options: Any) -> dict[str, Any]:
    """The vacuum resonant table GPEC itself reported, per rational surface.

    The counterpart of :func:`_gpec_resonant_table`, and deliberately *not* a
    branch inside it: that one derives the total-field table from the mapped
    spectral array, and there is no vacuum spectral array to derive from -- the
    IDS carries one field per mode. So these numbers are read, not derived, and
    a product mapped before the mapper recorded them has none.

    Two differences from the derived table a reader of the figure should know
    about. There is no harmonic band to fall outside of, because nothing here
    reads the spectral field, so every rational surface the run reported is
    drawn -- the vacuum figure can show resonances the total one does not. And
    the numbers carry GPEC's accuracy rather than the derivation's, which is the
    better of the two: the derived phase reproduces GPEC's own to 0.026 degrees
    on the reference, but it does reproduce it rather than being it.
    """
    cell = _mhd_linear_eigenfunction_cell(ods, **options)
    n_tor = int(cell["n_tor"])
    _, surfaces = _gpec_rational_surfaces(ods, n_tor, int(cell["time_slice"]))
    if not surfaces:
        raise ValueError(_no_rational_geometry_message(ods, n_tor, int(cell["time_slice"])))
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for surface in surfaces:
        m_pol = int(round(n_tor * surface["q"]))
        width = surface.get("w_isl_v")
        real = surface.get("phi_res_v_real")
        imaginary = surface.get("phi_res_v_imag")
        if width is None or real is None or imaginary is None:
            missing.append(f"{m_pol}/{n_tor}")
            continue
        if not (np.isfinite(width) and np.isfinite(real) and np.isfinite(imaginary)):
            # The run wrote no vacuum pair for this surface; the mapper records
            # NaN rather than dropping the row, so the gap is visible here.
            missing.append(f"{m_pol}/{n_tor}")
            continue
        if not width > 0.0:
            missing.append(f"{m_pol}/{n_tor}")
            continue
        flux = complex(real, imaginary)
        rows.append({
            "psi_n": float(surface["psi_n"]),
            "q": float(surface["q"]),
            "m_pol": m_pol,
            "Phi_res": flux,
            "phase": float(np.angle(flux)),
            "w_isl": float(width),
        })
    if not rows:
        raise ValueError(
            f"this mhd_linear product records no usable vacuum resonant pair for "
            f"n={n_tor} on any of its {len(surfaces)} rational surfaces, so "
            "field='vacuum' has nothing to draw. GPEC's w_isl_v and Phi_res_v "
            "are read rather than derived -- the IDS carries the total spectral "
            "field only -- so a product mapped before the mapper recorded them "
            "has to be mapped again, or drawn with field='total'"
        )
    return {"cell": cell, "n_tor": n_tor, "rows": rows, "missing": missing}


def _build_gpec_resonant_profile(
    ods: Any, *, key: str, y_label: str, description: str, **options: Any
) -> Profile1D:
    """One marker per rational surface, against normalized poloidal flux."""
    table = _gpec_resonant_table(ods, **options)
    rows = table["rows"]
    psi = np.asarray([row["psi_n"] for row in rows], dtype=float)
    raw = [row[key] for row in rows]
    y = np.asarray([abs(value) for value in raw], dtype=float)
    series = (
        Series(
            x=psi, y=y,
            label=", ".join(f"m={row['m_pol']}" for row in rows[:4])
            + (" ..." if len(rows) > 4 else ""),
        ),
    )
    return Profile1D(
        series=series,
        coordinate_label=r"$\psi_N$",
        y_label=y_label,
        title=(
            f"{description} — n={table['n_tor']}, {len(rows)} rational surfaces"
            " (derived from the mapped flux, not read from the IDS)"
        ),
    )


def _build_mhd_linear_profile_resonant_flux(ods: Any, **options: Any) -> Profile1D:
    return _build_gpec_resonant_profile(
        ods, key="Phi_res", y_label=r"$|\Phi_{res}|$ [T]",
        description="Pitch-resonant flux", **options,
    )


def _build_mhd_linear_profile_island_width(ods: Any, **options: Any) -> Profile1D:
    return _build_gpec_resonant_profile(
        ods, key="w_isl", y_label=r"$w_{isl}$ [$\psi_N$]",
        description="Saturated island width", **options,
    )


RECIPES["mhd_linear_profile_resonant_flux"] = CallableRecipe(
    builder=_build_mhd_linear_profile_resonant_flux,
    description="Pitch-resonant flux per rational surface, derived from the mapped "
                "spectral field.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)

RECIPES["mhd_linear_profile_island_width"] = CallableRecipe(
    builder=_build_mhd_linear_profile_island_width,
    description="Saturated island width per rational surface, derived from the mapped "
                "spectral field.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)


RECIPES["mhd_linear_profile_displacement"] = CallableRecipe(
    builder=_build_mhd_linear_profile_displacement,
    description="DCON displacement eigenfunction per poloidal harmonic against psi_n.",
    reads=_mhd_linear_profile_reads("displacement_perpendicular"),
    backend=NEUTRAL,
)

RECIPES["mhd_linear_profile_b_field_perturbed"] = CallableRecipe(
    builder=_build_mhd_linear_profile_b_field_perturbed,
    description="DCON normal perturbed field per poloidal harmonic against psi_n.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)

# ---------------------------------------------------------------------------
# GPEC mode spectrum and island overlap (migration slice V5)
# ---------------------------------------------------------------------------

def _mhd_linear_spectral_amplitude(ods: Any, **options: Any) -> dict[str, Any]:
    """The mapped ``(psi_n, m)`` perturbed flux of one cell, as an amplitude.

    The same cell selection the eigenfunction profiles use, so two figures
    drawn from one ODS with the same options describe one mode.
    """
    cell = _mhd_linear_eigenfunction_cell(ods, **options)
    base = cell["base"]
    real = _array(ods, f"{base}.plasma.b_field_perturbed.coordinate1.real")
    imaginary = _array(ods, f"{base}.plasma.b_field_perturbed.coordinate1.imaginary")
    if real is None or imaginary is None:
        raise ValueError(
            "mhd_linear ODS carries a grid but no perturbed flux for time slice "
            f"{cell['time_slice']}, n={cell['n_tor']}"
        )
    amplitude = np.hypot(np.asarray(real, dtype=float), np.asarray(imaginary, dtype=float))
    psi_n, harmonics = cell["psi_n"], cell["m"]
    if amplitude.shape != (psi_n.size, harmonics.size):
        raise ValueError(
            f"the perturbed flux has shape {amplitude.shape}, but the declared "
            f"(psi, m) grid is {(psi_n.size, harmonics.size)}"
        )
    if not np.isfinite(amplitude).any():
        raise ValueError("the mapped perturbed flux holds no finite amplitude to plot")
    cell["amplitude"] = amplitude
    return cell


def _mhd_linear_field_display(amplitude: np.ndarray, options: Mapping[str, Any]):
    """Resolve the display unit of a perturbed field; never imply one.

    ``unit="auto"`` is the default rather than the ``mT`` a magnetic field
    otherwise takes: a plasma response spans several decades between its
    resonant harmonics and the edges of the band, and which unit puts the
    median harmonic on a readable axis is the data's business.  The unit
    reaches the axis label either way, so gauss is never mistaken for tesla.
    """
    return resolve_display(
        "T", unit=options.get("unit", "auto"), subject="mhd_linear", data=amplitude,
    )


def _build_mhd_linear_field_spectrum(ods: Any, **options: Any) -> Field2D:
    """The whole ``(psi_n, m)`` amplitude map of one mode's perturbed flux."""
    cell = _mhd_linear_spectral_amplitude(ods, **options)
    psi_n, harmonics = cell["psi_n"], cell["m"]
    amplitude = cell["amplitude"]
    # The unit is chosen from the per-radius envelope, not from the whole
    # map: most of a (psi_N, m) map is the band edge, so the median over
    # every cell characterises the noise floor rather than anything a reader
    # looks at.
    display = _mhd_linear_field_display(
        np.nanmax(np.where(np.isfinite(amplitude), amplitude, -np.inf), axis=1), options
    )
    title = (
        f"Perturbed normal flux spectrum — n={cell['n_tor']}"
        + _mhd_linear_energy_note(cell)
    )
    return Field2D(
        # dim1 of the mapped grid is the radial label and dim2 the harmonic,
        # so the amplitude transposes into Field2D's (vertical, horizontal).
        r=psi_n,
        z=harmonics,
        values=np.ascontiguousarray(amplitude.T) * display.scale,
        value_label=rf"$|b_\psi|$ [{display.unit}]",
        x_label=r"$\psi_N$",
        y_label=r"poloidal harmonic $m$",
        title=title,
        # A flux label against a mode number: the axes share no unit, and an
        # equal aspect would squeeze the map into a line.
        aspect_equal=False,
        display=display,
    )


def _build_mhd_linear_spectrum_b_field_perturbed(ods: Any, **options: Any) -> Profile1D:
    """The harmonic spectrum at one flux surface.

    The default surface is the outermost one the run mapped -- GPEC's control
    surface, which is where the spectrum this replaces was read.  ``psi_n=``
    names another; either way the title reports the surface actually drawn,
    because the mapped radial grid is GPEC's own and clusters around the
    singular surfaces rather than landing on round numbers.
    """
    cell = _mhd_linear_spectral_amplitude(ods, **options)
    psi_n, harmonics = cell["psi_n"], cell["m"]
    amplitude = cell["amplitude"]
    requested = options.get("psi_n")
    if requested is None:
        index = int(np.argmax(psi_n))
    else:
        target = float(requested)
        low, high = float(np.min(psi_n)), float(np.max(psi_n))
        if not low <= target <= high:
            # Snapping would draw the boundary spectrum under a label naming
            # the surface the caller asked for. GPEC's grid stops short of
            # psi_N = 1, so "1.0" is a request outside it and has to say so.
            raise ValueError(
                f"psi_n={target:g} is outside the mapped radial grid "
                f"[{low:.6f}, {high:.6f}] for n={cell['n_tor']}"
            )
        index = int(np.argmin(np.abs(psi_n - target)))
    surface = float(psi_n[index])
    values = amplitude[index, :]
    display = _mhd_linear_field_display(values, options)
    where = (
        "outermost mapped surface" if requested is None
        else f"nearest to {float(requested):g}"
    )
    return Profile1D(
        series=(
            Series(x=harmonics, y=values * display.scale, label=rf"$\psi_N$={surface:.4f}"),
        ),
        coordinate_label=r"poloidal harmonic $m$",
        y_label=rf"$|b_\psi|$ [{display.unit}]",
        y_unit=display.unit,
        title=(
            f"Perturbed normal flux spectrum — n={cell['n_tor']}, "
            rf"$\psi_N$={surface:.4f} ({where})"
        ),
        display=display,
    )


def _pedestal_reference_lines(options: Mapping[str, Any]) -> tuple[ReferenceLine, ...]:
    """The pedestal-top marker, drawn only when the caller carries one.

    D-05: a figure shows the boundary its own result carries, with the method
    that produced it, and never a hard-coded window.  ``pedestal=`` takes a
    :class:`~vaft.process.profile.PedestalTop`; without one the figure draws
    no boundary at all.  Falling back to the process layer's 0.85 would put a
    line labelled "pedestal top" on a figure where nothing had been fitted,
    which is the failure D-05 exists to prevent.
    """
    pedestal = options.get("pedestal")
    if pedestal is None:
        return ()
    if pedestal.coordinate != "psi_norm":
        raise ValueError(
            f"the pedestal top is in {pedestal.coordinate!r}; this figure's abscissa "
            "is normalized poloidal flux, and nothing here can convert between them"
        )
    return (
        ReferenceLine(
            x=float(pedestal.position),
            label=(
                rf"pedestal top ({pedestal.quantity}, {pedestal.method})"
                + (f": {pedestal.reason}" if pedestal.reason else "")
            ),
        ),
    )


def _build_mhd_linear_profile_chirikov(ods: Any, **options: Any) -> Profile1D:
    """Island overlap per rational surface, with the K = 1 criterion drawn.

    The surface definition -- each island's width over the distance to its
    nearest neighbour -- because that is the one GPEC reports as ``K_isl``,
    so the curve is comparable with a run's own file.
    """
    from vaft.process.perturbation import chirikov

    table = _gpec_resonant_table(ods, **options)
    rows = table["rows"]
    psi = np.asarray([row["psi_n"] for row in rows], dtype=float)
    width = np.asarray([row["w_isl"] for row in rows], dtype=float)
    if psi.size < 2:
        raise ValueError(
            "island overlap is measured against a neighbour, and "
            f"n={table['n_tor']} resonates at {psi.size} surface(s) inside the "
            "mapped harmonic band"
        )
    k_isl = chirikov(psi, width, definition="surface")
    span = np.asarray([psi.min(), psi.max()], dtype=float)
    return Profile1D(
        series=(
            Series(
                x=psi, y=k_isl,
                label=", ".join(f"m={row['m_pol']}" for row in rows[:4])
                + (" ..." if len(rows) > 4 else ""),
            ),
            # The criterion itself, as a series rather than a styling
            # flourish, so it reaches to_xarray and the plotly backend with
            # the rest of the figure.
            Series(x=span, y=np.ones(2), label="K = 1 (islands touch)"),
        ),
        coordinate_label=r"$\psi_N$",
        y_label=r"$K_{isl}$",
        title=(
            f"Island overlap — n={table['n_tor']}, {len(rows)} rational surfaces "
            "(derived from the mapped flux, not read from the IDS)"
        ),
        reference_lines=_pedestal_reference_lines(options),
    )


def _mhd_linear_flux_surface_mesh(ods: Any, base: str) -> dict[str, Any]:
    """The ``R(psi_N, theta)`` / ``z(psi_N, theta)`` mesh one cell was solved on.

    Real space is not recoverable from the spectral field alone: the poloidal
    angle is DCON's own, set by the run's jacobian, so an equilibrium's
    ``psi(R, Z)`` map finds the same flux surfaces but labels their points
    differently.
    """
    system = f"{base}.plasma.coordinate_system"
    psi_n = _array(ods, f"{system}.grid.dim1")
    theta = _array(ods, f"{system}.grid.dim2")
    r_values = _array(ods, f"{system}.r")
    z_values = _array(ods, f"{system}.z")
    if psi_n is None or theta is None or r_values is None or z_values is None:
        raise ValueError(
            "mhd_linear carries no flux-surface mesh for this mode, so its "
            "result cannot be drawn in real space; map the run again with "
            "include_geometry=True"
        )
    psi_n = np.asarray(psi_n, dtype=float)
    theta = np.asarray(theta, dtype=float)
    r_values = np.asarray(r_values, dtype=float)
    z_values = np.asarray(z_values, dtype=float)
    expected = (psi_n.size, theta.size)
    for name, values in (("r", r_values), ("z", z_values)):
        if values.shape != expected:
            raise ValueError(
                f"coordinate_system.{name} has shape {values.shape} against a "
                f"declared (psi_N, theta) grid of {expected}"
            )
    span = float(theta[-1] - theta[0])
    if not np.isclose(span, 1.0, atol=1e-9):
        # Every reader here multiplies by 2*pi. A mesh in radians would pass
        # through that unnoticed and put the island phase out by 2*pi.
        raise ValueError(
            f"the flux-surface mesh's poloidal angle spans {span!r}, not one "
            "circuit normalized to 1"
        )
    if not np.all(np.diff(psi_n) > 0):
        # The radial interpolation below is np.interp, which does not sort and
        # does not complain: a non-monotonic grid would return numbers rather
        # than an error.
        raise ValueError(
            "the flux-surface mesh's radial grid is not strictly increasing, so "
            "a position cannot be interpolated on it"
        )
    return {"psi_n": psi_n, "theta": theta, "r": r_values, "z": z_values}


#: The ``jac_type`` whose poloidal angle a ``coordinate_system`` mesh can be
#: relabelled into the PEST angle from, given only the ``R`` it carries.
#:
#: Being a straight-field-line system is *not* the property that matters here,
#: which is how this figure first went wrong. Hamada, PEST and Boozer are all
#: straight-field-line systems, but each pairs its poloidal angle with its own
#: toroidal angle, and only PEST's is the machine angle ``phi``. So
#: ``m theta - n phi`` is the helical phase in the PEST angle alone, and a
#: mesh in any other angle has to be converted before it can carry one.
#: Measured on the DIII-D GPEC example, whose mesh is Hamada (provenance in
#: :func:`_build_mhd_linear_geometry_island`): its poloidal angle departs from
#: the equilibrium's PEST angle by up to 0.9447 rad
#: peak-to-peak at ``q = 2`` and 1.2923 rad at ``q = 5``, so pairing it with the
#: machine ``phi`` spreads an ``m``-lobed island's lobes over up to ``m`` times
#: that in helical phase -- more than a whole period by ``m = 5`` -- where
#: every lobe of one island is at one phase by definition.
#:
#: :data:`vaft.process.equilibrium.DCON_JACOBIAN_ANGLE_WEIGHTS` holds the
#: weight of each named jacobian; ``boozer``, ``park`` and ``equal_arc`` need
#: ``|B|`` or ``B_p`` on the same mesh, which the IDS does not carry.
_PEST_CONVERTIBLE_JACOBIANS = frozenset({"hamada", "pest"})


def _gpec_solver_tag(ods: Any, tag: str, n_tor: int, time_slice: int | None) -> str:
    """One ``<solver>`` child of ``code.parameters``, for a (slice, mode).

    Read the two shapes ``code.parameters`` arrives in, as
    :func:`_mhd_linear_solver_names` does.  ``""`` means the run recorded
    nothing under *tag*; no caller may read that as a value, because "the run
    did not say" and "the run said this" are different statements.
    """
    parameters = _get(ods, "mhd_linear.code.parameters", "") or ""
    if isinstance(parameters, str):
        candidates: list[str] = []
        for attributes, body in re.findall(r"<solver\b([^>]*)>(.*?)</solver>", parameters, re.S):
            named = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
            if named.get("n_tor") != str(int(n_tor)):
                continue
            if time_slice is not None and named.get("time_slice") not in (None, str(int(time_slice))):
                continue
            pattern = re.escape(tag)
            found = re.search(rf"<{pattern}>([^<]*)</{pattern}>", body)
            if found:
                candidates.append(found.group(1).strip().lower())
        return candidates[-1] if candidates else ""

    def _children(node: Any, tag_name: str) -> list[Any]:
        if not isinstance(node, Mapping) or tag_name not in node:
            return []
        value = node[tag_name]
        return list(value) if isinstance(value, (list, tuple)) else [value]

    for solver in _children(parameters, "solver"):
        if "@n_tor" not in solver or int(_scalar(solver["@n_tor"])) != int(n_tor):
            continue
        if time_slice is not None and "@time_slice" in solver:
            if int(_scalar(solver["@time_slice"])) != int(time_slice):
                continue
        if tag in solver:
            return str(_scalar(solver[tag])).strip().lower()
    return ""


def _gpec_jacobian(ods: Any, n_tor: int, time_slice: int | None) -> str:
    """The flux coordinates one GPEC (slice, mode) was solved in."""
    return _gpec_solver_tag(ods, "jacobian", n_tor, time_slice)


#: The equilibrium helicity the C-44 island-phase law was measured at.
#:
#: GPEC's own ``helicity = ipd * btd``, the product of the signs of the
#: plasma current and the toroidal field as it reads them off the equilibrium
#: (``gpec/gpec.f:427``; see ``vaft.machine_mapping.conventions``, which
#: records that this is the quantity GPEC's toroidal-angle and output
#: conjugation rules turn on). The relation between
#: ``arg(Phi_res)`` and the helical potential's phase carries a conjugation
#: whose sense follows the orientation of the code's angles against the
#: machine's helicity, and the FLARE traces that settle it were run on a
#: ``helicity = -1`` equilibrium only (convention C-44). It is a measured
#: convention, not a derived one, so the other sign is refused rather than
#: guessed.
_C44_MEASURED_HELICITY = -1.0


def _gpec_helicity(ods: Any, n_tor: int, time_slice: int | None) -> float:
    """The helicity one GPEC (slice, mode) recorded, or NaN if it recorded none.

    Zero is "none" rather than a value: GPEC's helicity is ``ipd * btd`` with
    both factors in ``{-1, +1}``, so it is never zero, and
    ``vaft.code.gpec``'s reader defaults a missing ``helicity`` attribute to
    the integer 0 (``_gpec_output._read_control``). A run whose control file
    carries no helicity therefore arrives here as 0, and reporting that back as
    a recorded value would be reporting the reader's default as the run's.
    """
    recorded = _gpec_solver_tag(ods, "helicity", n_tor, time_slice)
    try:
        value = float(recorded)
    except (TypeError, ValueError):
        return float("nan")
    return float("nan") if value == 0.0 else value


def _surface_at(
    mesh: Mapping[str, Any], psi_target, columns: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(R, z)`` along one poloidal circuit at ``psi_target``.

    ``psi_target`` is a scalar for a flux surface, or one value per sample for
    a curve that wanders in and out of one -- which is what an island
    separatrix is.  ``columns`` says which of the mesh's poloidal angles each
    sample belongs to, for a curve that does not start at ``theta = 0``;
    without it the samples are the mesh's own angles in order.  Interpolation
    is radial only, so nothing is interpolated in theta either way.
    """
    psi_n = mesh["psi_n"]
    if columns is None:
        columns = np.arange(mesh["theta"].size)
    columns = np.asarray(columns, dtype=int)
    theta_count = columns.size
    targets = np.broadcast_to(np.asarray(psi_target, dtype=float), (theta_count,))
    # Outside the mapped radial range there is no geometry, and np.interp
    # clamps silently -- which would draw an island with a flat side pressed
    # against the last mapped surface and no sign that the curve had left the
    # mesh. NaN breaks the curve there instead, which is what the data says.
    # It is not an edge case: GPEC's grid stops short of psi_N = 1, so the
    # outermost resonance of a strongly driven run routinely reaches past it.
    inside = (targets >= psi_n[0]) & (targets <= psi_n[-1])
    r_out = np.full(theta_count, np.nan, dtype=float)
    z_out = np.full(theta_count, np.nan, dtype=float)
    for index in np.flatnonzero(inside):
        column = columns[index]
        r_out[index] = np.interp(targets[index], psi_n, mesh["r"][:, column])
        z_out[index] = np.interp(targets[index], psi_n, mesh["z"][:, column])
    return r_out, z_out


def _first_island_x_point(excursion: np.ndarray) -> int:
    """The sample to start an island's separatrix circuit at: its first X-point.

    An m-lobed island has m X-points, and when the poloidal sample count is a
    multiple of m they fall on equivalent samples whose excursions agree to
    rounding. ``argmin`` then picks whichever the platform's ``cos`` rounds
    lower, so the same figure came out with its samples rotated by a whole lobe
    from one CPU to the next. Every sample within rounding of the minimum is an
    equally good X-point; taking the first makes the circuit reproducible. The
    band, 1e-9 of the peak excursion, is far above float64 rounding (~1e-16)
    and far below the gap to the next sample off an X-point (~1e-2 of the peak
    at any mesh that can draw a lobe).
    """
    if not np.isfinite(excursion).all():
        raise ValueError(
            "the island separatrix excursion is not finite everywhere (a NaN "
            "helical phase or width), so it has no X-point to start from"
        )
    floor = float(np.min(excursion)) + 1e-9 * float(np.max(excursion))
    return int(np.flatnonzero(excursion <= floor)[0])


def _build_mhd_linear_geometry_island(ods: Any, **options: Any) -> GeometryLayers:
    r"""The island separatrices a GPEC result implies, in the poloidal plane.

    Each rational surface carries a saturated island of full width ``w_isl``
    in normalized flux, whose separatrix is
    ``psi = psi_r +- (w/2) |cos(xi/2)|`` at helical phase
    ``xi = m theta* - n phi - (arg(Phi_res) - pi/2)`` -- the constant-psi
    pendulum separatrix,
    :func:`vaft.formula.stability.island_separatrix_half_width`, with
    ``theta*`` the PEST straight-field-line angle.  These are the islands the
    resonant flux implies as an equivalent constant-psi width, which is why
    the figure is read against the vacuum case rather than as a prediction.

    The half-angle matters and is the whole shape.  ``(w/2) cos(xi)`` -- what
    the legacy figure drew, and what a reader reconstructing "width times a
    ripple" writes down -- is not a separatrix: its two branches cross
    wherever ``cos(xi) = 0``, so they meet ``2m`` times per circuit instead
    of ``m``, and the lobes it closes are centred on ``xi = pi``, which is
    where the *X-points* are.  ``|cos(xi/2)|`` is ``w/2`` at the O-point
    (``xi = 0``), falls to zero at the X-point (``xi = pi``) and is
    ``2 pi``-periodic in ``xi``, so the section closes into ``m`` lobes with
    an X-point between each pair.

    **The O-point sits at ``xi = arg(Phi_res) - pi/2``, not at
    ``-arg(Phi_res)``** (C-44).  ``Phi_res`` is a *normal-field* harmonic --
    GPEC calls it the pitch resonant flux normalized by the surface area and
    writes it in tesla -- while the field-line Hamiltonian's potential is the
    flux function, and harmonic ``k`` of the two differ by a factor
    ``i k m``.  The ``1/(k m)`` modulus is already inside ``w_isl``; the
    ``1/i`` is a quarter period nothing in ``w_isl`` carries.  Measured, not
    derived: a FLARE Poincare trace of the DIII-D GPEC example's vacuum
    ``n = 1`` field at ``q = 2`` puts the O-point 2.1 degrees from where this
    law places it, against 128 degrees for the law this figure used.  The two
    laws are compared on the harmonic of the field that was traced; the
    relation is a statement about ``Phi_res`` as a quantity -- a normal field
    rather than a flux function -- so it holds for the total harmonic this
    figure draws from too, but only the vacuum one has a traced island to
    check against, because an ideal response shields the resonant field it is
    derived from.  ``arg(I_res)``, which C-20 names and which the resonant
    table also carries, is the same number -- ``gpec/gpout.f`` builds both from
    one jump through real scale factors of one sign.

    Equivalently in C-44's own terms: the helical potential's phase is
    ``delta = pi/2 - arg(Phi_res)``, and ``V = -(w/4)**2 cos(xi + delta)`` has
    its O-point where ``xi = -delta``.  Potential phase and O-point location
    are the same statement with opposite sign, which is worth saying because
    quoting one as the other inverts the law.

    **The phase reference is measured at one helicity.** Whether the relation
    conjugates follows the orientation of the code's angles against the
    machine's helicity, and the traces that settle it were run at
    ``helicity = -1`` only.  A run recording the other sign is refused rather
    than drawn with a law nobody measured there.

    **The poloidal angle is relabelled into the PEST angle.**  Hamada, PEST
    and Boozer all make field lines straight, but each pairs its poloidal
    angle with its own toroidal angle, and PEST's is the machine angle
    ``phi``; so ``m theta - n phi`` is the helical phase in the PEST angle and
    in no other.  The mesh carries DCON's own angle, set by the run's
    jacobian, and
    :func:`vaft.process.equilibrium.pest_angle_from_jacobian_angle` converts
    it from the mesh's own ``R``.  Only ``hamada`` and ``pest`` can be
    converted that way; ``boozer``, ``park`` and ``equal_arc`` weight the
    angle by ``|B|`` or ``B_p``, which no ``coordinate_system`` mesh carries,
    and are refused.  Drawing a Hamada angle as though it were the helical
    one is not a small error: on the DIII-D example that angle departs from
    the equilibrium's PEST angle by up to 0.9447 rad peak-to-peak at
    ``q = 2`` and 1.2923 rad at ``q = 5``, which scatters an ``m``-lobed
    island's lobes over up to ``m`` times that in helical phase, where one
    island's lobes are at one phase by definition.

    **Provenance of the R-01 numbers above** (D-13, 2026-09-28, which admits
    GPEC's own example into public VAFT on the strength of this record): DIII-D
    147131 @ 2300 ms, GPEC ``v1.5.5-378-gf06e6ab``, ``jac_type = "hamada"``,
    equilibrium ``g147131.02300_DIIID_KEFIT`` (SHA-256
    ``35bf902f...bfe579``) with ``gpec_profile_output_n1.nc`` (SHA-256
    ``8c17f967...2a16b5``) for the angles and ``gpec_cbrzphi_n1.out`` (SHA-256
    ``718da784...05a8fa``) for the trace.  The trace is FLARE ``7ad6d2dc``'s
    ``poincare_map_psiN`` over ``psi_N`` in [0.533644, 0.653644] -- the ``q = 2``
    surface plus and minus a 0.06 span -- 45 field lines x 300 punctures,
    ``nsym = 1``, on one ``Gpec`` element carrying the vacuum (coil) field at
    ``|c_1| = 1`` with no ``n = 3`` element, so a single toroidal harmonic is
    live.  The full hashes, the fit that reads ``xi_O`` off the punctures and
    the rest of the record are in
    ``test/test_gpec_island_geometry.py::R01_PROVENANCE``.

    **``field`` is required and has no default** -- ``"total"`` or
    ``"vacuum"``, see :data:`ISLAND_FIELD_SOURCES`.  They are different
    physical objects on the same axes: ``"total"`` is the ideal response's own
    resonant flux, derived from the mapped spectral field, and ``"vacuum"`` is
    GPEC's ``w_isl_v`` / ``Phi_res_v``, read from the rational-surface block.
    On the DIII-D example they differ by 20 % in width at ``q = 2``, a factor
    2.1 at ``q = 4`` and up to 3.1 rad in phase, so a default would make a
    reader's answer depend on a keyword nobody typed.  The vacuum pair is the
    one with a traced island -- an ideal response shields the resonant field
    the total harmonic is derived from -- and the total pair is the one the
    ideal solve is about; which to read is the question, not a convenience.
    The title names the choice.

    ``phi_deg`` selects the toroidal slice (default 0).  Its sign is
    :func:`vaft.formula.stability.helical_phase`'s: the helical phase is
    ``m theta - n phi``, so the pattern advances in ``theta`` as ``phi``
    grows.  The figure this replaces added ``+n phi`` instead, which agrees
    at ``phi = 0`` -- its own default, and so every legacy figure drawn from
    it -- and rotates the pattern the other way anywhere else.
    """
    from vaft.formula.stability import helical_phase, island_separatrix_half_width
    from vaft.process.equilibrium import pest_angle_from_jacobian_angle

    requested = options.get("field")
    if requested not in ISLAND_FIELD_SOURCES:
        raise ValueError(
            f"field={requested!r} is not one of {sorted(ISLAND_FIELD_SOURCES)}; "
            "it is required and has no default, because the total and vacuum "
            "resonant pairs are different physical objects drawn on the same "
            "axes (20 % apart in width and up to 3.1 rad apart in phase on the "
            "DIII-D reference) and the figure would not say which it drew. "
            + "; ".join(f"{name!r} is {text}"
                        for name, text in ISLAND_FIELD_SOURCES.items())
        )
    table = (_gpec_resonant_table(ods, **options) if requested == "total"
             else _gpec_vacuum_resonant_table(ods, **options))
    cell = table["cell"]
    mesh = _mhd_linear_flux_surface_mesh(ods, cell["base"])
    n_tor = table["n_tor"]
    jacobian = _gpec_jacobian(ods, n_tor, cell["time_slice"])
    if jacobian not in _PEST_CONVERTIBLE_JACOBIANS:
        raise ValueError(
            f"this run solved in {jacobian or 'unrecorded'} coordinates, whose "
            "poloidal angle cannot be relabelled into the PEST angle from the "
            "mesh's R alone -- and the PEST angle is the only one whose "
            "toroidal partner is the machine phi, so it is the only one in "
            "which m*theta - n*phi is the helical phase of a fixed-phi "
            "section; convertible jacobians are "
            f"{sorted(_PEST_CONVERTIBLE_JACOBIANS)}"
        )
    helicity = _gpec_helicity(ods, n_tor, cell["time_slice"])
    if not np.isclose(helicity, _C44_MEASURED_HELICITY, atol=1e-9):
        # "Recorded none" reaches here as NaN, and printing that as a number
        # reads as nothing at all.
        recorded = ("no helicity (a missing attribute, or the 0 GPEC's reader "
                    "defaults one to)" if not np.isfinite(helicity)
                    else f"helicity {helicity:g}")
        raise ValueError(
            f"this run recorded {recorded}, and the island phase "
            f"reference is measured only at helicity {_C44_MEASURED_HELICITY:g} "
            "(C-44): the relation between arg(Phi_res) and the helical "
            "potential's phase carries a conjugation whose sense follows the "
            "code's angles against the machine helicity, and no Poincare trace "
            "has settled the other sign, so the O-points would be drawn from a "
            "law nobody measured there"
        )
    phi_deg = float(options.get("phi_deg", 0.0))
    phi_rad = np.deg2rad(phi_deg)
    # The mesh's poloidal angle is normalized to one circuit, with the last
    # sample repeating the first -- theta = 0 and theta = 1 are one point. The
    # full circuit is what the PEST conversion integrates over, and a
    # separatrix is traced twice, out and back, so the duplicate is dropped
    # after the conversion and the circuit closed explicitly below.
    theta_norm = mesh["theta"]

    boundary_r, boundary_z = _surface_at(mesh, float(np.max(mesh["psi_n"])))
    layers = [
        GeometryLayer(
            r=boundary_r, z=boundary_z, kind="polygon",
            label=f"outermost mapped surface ($\\psi_N$={float(np.max(mesh['psi_n'])):.4f})",
            style={"color": "feature:boundary", "linewidth": 1.5}, role="equilibrium",
        )
    ]
    clipped: list[str] = []
    for index, row in enumerate(table["rows"]):
        psi_r = float(row["psi_n"])
        m_pol = int(row["m_pol"])
        surface_r, surface_z = _surface_at(mesh, psi_r)
        if not np.isfinite(surface_r).all():
            raise ValueError(
                f"the m/n = {m_pol}/{n_tor} rational surface at psi_N={psi_r:.4f} "
                f"is entirely outside the mapped mesh "
                f"[{float(mesh['psi_n'][0]):.6f}, {float(mesh['psi_n'][-1]):.6f}], "
                "so neither it nor its island has a poloidal angle to be drawn on"
            )
        layers.append(
            GeometryLayer(
                r=surface_r, z=surface_z, kind="polygon",
                label="",
                style={"color": "emphasis:lower", "linewidth": 0.8, "linestyle": "--"},
                role="equilibrium",
            )
        )
        # Per surface, not once for the mesh: the conversion weight is a
        # function of R along the circuit, so each flux surface reparametrises
        # differently.
        theta_rad = pest_angle_from_jacobian_angle(theta_norm, surface_r, jacobian)[:-1]
        phase = helical_phase(theta_rad, phi_rad, m_pol, n_tor,
                              phase=row["phase"] - 0.5 * np.pi)
        excursion = island_separatrix_half_width(phase, float(row["w_isl"]))
        # Start the circuit at an X-point, and close it there. The separatrix
        # is traced outward once and back along the inward branch, and the two
        # branches meet only at the X-points; starting anywhere else leaves a
        # radial chord across the island where the trace turns around.
        start = _first_island_x_point(excursion)
        order = np.roll(np.arange(theta_rad.size), -start)
        order = np.append(order, order[0])
        rolled = np.roll(excursion, -start)
        # Close on the starting sample itself, not on min(): the start is the
        # first sample within the tie band, which need not be the exact minimum.
        excursion = np.append(rolled, rolled[0])
        outer_r, outer_z = _surface_at(mesh, psi_r + excursion, columns=order)
        inner_r, inner_z = _surface_at(mesh, psi_r - excursion, columns=order)
        if not np.isfinite(outer_r).all() or not np.isfinite(inner_r).all():
            clipped.append(f"{m_pol}/{n_tor}")
        layers.append(
            GeometryLayer(
                # One closed curve: the outward branch of the separatrix from
                # one X-point all the way round, then the inward branch traced
                # back to it. Both ends sit on that X-point, so the join and
                # the polygon's own closure are zero-length.
                r=np.concatenate([outer_r, inner_r[::-1]]),
                z=np.concatenate([outer_z, inner_z[::-1]]),
                kind="polygon",
                label=f"m/n = {m_pol}/{n_tor}, w={float(row['w_isl']):.4g} $\\psi_N$",
                # One palette colour per resonance, so an island and its
                # rational surface are read together across the figure.
                style={"color": palette(index)},
                role="equilibrium",
            )
        )
    provenance = ("derived from the mapped spectral field" if requested == "total"
                  else "read from the run's own vacuum resonant table")
    title = (
        f"Saturated island separatrices — {requested} field, n={n_tor}, "
        f"{len(table['rows'])} rational surfaces, $\\phi$={phi_deg:g}° "
        f"({provenance})"
    )
    if table.get("missing"):
        # Only the vacuum branch can have these: the mapper writes NaN for a
        # surface the run reported no vacuum pair for, rather than dropping the
        # row, so a figure that is short of resonances says so instead of
        # looking complete.
        absent = table["missing"]
        named = (f"m/n = {', '.join(absent)}" if len(absent) <= 3
                 else f"{len(absent)} resonances")
        title += (f"; {named} recorded no vacuum pair and are not drawn")
    if clipped:
        # Said on the figure rather than left to be read off a broken curve:
        # an island whose separatrix leaves the mapped mesh is drawn only as
        # far as the run went, and its full width is in the label. Named
        # individually while they fit on a line and counted after that, so a
        # run where most resonances run off the edge still has a readable
        # title.
        named = (
            f"m/n = {', '.join(clipped)}" if len(clipped) <= 3
            else f"{len(clipped)} resonances"
        )
        title += (
            f"; {named} reach past the outermost mapped surface and are drawn "
            "only as far as the run mapped"
        )
    return GeometryLayers(layers=tuple(layers), title=title)


_MHD_LINEAR_MESH_PATHS = (
    "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.grid.dim1",
    "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.grid.dim2",
    "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.r",
    "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.z",
)

RECIPES["mhd_linear_geometry_island"] = CallableRecipe(
    builder=_build_mhd_linear_geometry_island,
    description="Saturated island separatrices in the poloidal plane, derived from "
                "the mapped spectral field and drawn on the run's own flux-surface mesh.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1") + _MHD_LINEAR_MESH_PATHS,
    backend=NEUTRAL,
    # Its own field= vocabulary, declared here rather than as a second "field"
    # entry in the option schema: required, with no default -- the total and
    # vacuum resonant pairs are different physical objects on the same axes
    # (20 % apart in width and up to 3.1 rad apart in phase on the DIII-D
    # reference), so the caller says which (see the builder's docstring).
    choices={"field": ChoiceDeclaration(None, tuple(ISLAND_FIELD_SOURCES))},
)



# ---------------------------------------------------------------------------
# Field-line tracing
# ---------------------------------------------------------------------------

#: How a field map spaces its value axis; the ``scale=`` vocabulary.
VALUE_SCALES = ("log", "linear")

_B_FIELD_LINES = "plasma_initiation.b_field_lines"

_FIELD_LINE_READS = (
    f"{_B_FIELD_LINES}.{{i}}.grid.dim1",
    f"{_B_FIELD_LINES}.{{i}}.grid.dim2",
    f"{_B_FIELD_LINES}.{{i}}.starting_positions.r",
    f"{_B_FIELD_LINES}.{{i}}.starting_positions.z",
    f"{_B_FIELD_LINES}.{{i}}.lengths",
    f"{_B_FIELD_LINES}.{{i}}.open_fraction",
    f"{_B_FIELD_LINES}.{{i}}.time",
    "plasma_initiation.code.parameters",
)


def _field_line_plane(ods: Any, options: Mapping[str, Any]) -> int:
    """Which ``b_field_lines`` entry to draw, from ``time=`` or the first one.

    The array of structures is indexed by time, so ``time=`` picks an entry
    rather than a sample.  A time outside the recorded ones raises: snapping
    to the nearest end would draw a different plane under the caller's own
    label.
    """
    count = _count(ods, _B_FIELD_LINES)
    if not count:
        raise ValueError(
            "this ODS holds no plasma_initiation.b_field_lines entry; nothing "
            "has been traced into it."
        )
    times = np.array([
        float(np.asarray(_get(ods, f"{_B_FIELD_LINES}.{index}.time", np.nan)).ravel()[0])
        for index in range(count)
    ])
    requested = options.get("time")
    if requested is None:
        return 0
    requested = float(requested)
    known = times[np.isfinite(times)]
    if not known.size:
        raise ValueError(
            "time= cannot select a traced plane: no entry records its time"
        )
    match = np.flatnonzero(times == requested)
    if not match.size:
        # A plane is a traced object, not a sample of a continuous signal:
        # there is nothing between two of them to interpolate and nothing
        # about the nearest that makes it the one the caller asked for.
        raise ValueError(
            f"time={requested:g} s is not one of the traced planes "
            f"({', '.join(format(t, 'g') for t in known)} s). Each entry is "
            "a separate trace rather than a sample of a signal, so there is "
            "nothing between two of them; name one of these."
        )
    return int(match[0])


def _plane_angle(ods: Any, index: int) -> float:
    """The toroidal angle the mapper recorded for entry ``index`` [deg].

    ``b_field_lines`` has no toroidal coordinate, so the writer puts the
    angle in ``code.parameters``.  A missing one comes back as NaN and is
    left out of the title rather than guessed: a connection-length map at an
    unnamed angle is still a map, but an angle invented for it is a claim.
    """
    parameters = _get(ods, "plasma_initiation.code.parameters", None)
    if not parameters:
        return float("nan")
    pattern = (r'<field_line_plane[^>]*\bindex="%d"[^>]*\bphi_deg="([^"]+)"' % index)
    found = re.search(pattern, str(parameters))
    if found is None:
        return float("nan")
    try:
        return float(found.group(1))
    except ValueError:  # pragma: no cover - the writer formats a repr
        return float("nan")


def _build_field_line_topology_field_connection_length(ods: Any, **options: Any) -> Field2D:
    """Connection length over the rectangular plane the lines were launched from.

    The image is built by matching each line's own starting position onto the
    declared grid, never by reshaping the flat list and hoping the order was
    the one this builder expects.  That order is exactly what goes wrong: a
    FLARE mesh runs its first axis fastest while its header prints the axes
    the other way round, and on the square grids these maps usually have, the
    wrong choice transposes the picture and still fits.
    """
    scale = str(options.get("scale", "log"))
    index = _field_line_plane(ods, options)
    entry = f"{_B_FIELD_LINES}.{index}"
    grid_r = np.asarray(_get(ods, f"{entry}.grid.dim1"), dtype=float).ravel()
    grid_z = np.asarray(_get(ods, f"{entry}.grid.dim2"), dtype=float).ravel()
    r = np.asarray(_get(ods, f"{entry}.starting_positions.r"), dtype=float).ravel()
    z = np.asarray(_get(ods, f"{entry}.starting_positions.z"), dtype=float).ravel()
    lengths = np.asarray(_get(ods, f"{entry}.lengths"), dtype=float).ravel()
    if not (r.size == z.size == lengths.size):
        raise ValueError(
            f"{entry}: {r.size} starting r, {z.size} starting z and "
            f"{lengths.size} lengths; each line needs all three"
        )

    rows = _grid_index(z, grid_z, entry, "dim2")
    columns = _grid_index(r, grid_r, entry, "dim1")
    # Counted on the nodes rather than on the values that land there: a line
    # the tracer could not follow has a NaN length and still occupies its
    # node, so asking which cells came out finite would call a real result a
    # collision. `vaft.process.equilibrium.connection_length_map` writes NaN
    # for every seed outside the wall, so that is the common case, not a
    # corner one.
    occupied = rows * grid_r.size + columns
    if np.unique(occupied).size != lengths.size:
        duplicated = lengths.size - int(np.unique(occupied).size)
        raise ValueError(
            f"{entry}: {duplicated} of {lengths.size} lines share a grid node "
            "with another; the starting positions and the declared grid do "
            "not describe the same plane"
        )
    values = np.full((grid_z.size, grid_r.size), np.nan)
    values[rows, columns] = lengths

    # A connection-length map runs from about a metre to the tracing limit,
    # so on a linear ramp every value below the top decade shares one colour
    # and the lobe structure the map exists to show is invisible. Zero-length
    # cells cannot sit on a log axis; they are blanked and counted in the
    # title rather than quietly clipped to the smallest colour.
    blanked = 0
    if scale == "log":
        zero = np.isfinite(values) & (values <= 0.0)
        blanked = int(np.count_nonzero(zero))
        values = np.where(zero, np.nan, values)

    time = float(np.asarray(_get(ods, f"{entry}.time", np.nan)).ravel()[0])
    angle = _plane_angle(ods, index)
    title = "Connection length"
    if np.isfinite(angle):
        title += f" — φ = {angle:g}°"
    if np.isfinite(time):
        title += f", t = {time:g} s"
    open_fraction = _get(ods, f"{entry}.open_fraction", None)
    if open_fraction is not None:
        title += f"; {float(open_fraction) * 100:.0f}% of lines reach the wall"
    if blanked:
        title += f"; {blanked} cell(s) of zero length left blank"
    label = r"$L_c$ [m]" + (", log scale" if scale == "log" else "")
    return Field2D(
        r=grid_r,
        z=grid_z,
        values=values,
        value_label=label,
        title=title,
        value_scale=scale,
    )


def _grid_index(positions: np.ndarray, axis: np.ndarray, entry: str, name: str) -> np.ndarray:
    """Where each position sits on ``axis``, refusing any that is not on it."""
    order = np.argsort(axis, kind="stable")
    sorted_axis = axis[order]
    candidate = np.clip(np.searchsorted(sorted_axis, positions), 0, sorted_axis.size - 1)
    if not np.array_equal(sorted_axis[candidate], positions):
        off = int(np.count_nonzero(sorted_axis[candidate] != positions))
        raise ValueError(
            f"{entry}: {off} starting position(s) do not lie on grid.{name}; "
            "the grid this entry declares is not the plane its lines were "
            "launched from"
        )
    return order[candidate]


RECIPES["field_line_topology_field_connection_length"] = CallableRecipe(
    builder=_build_field_line_topology_field_connection_length,
    description="Total connection length over one traced poloidal plane.",
    reads=_FIELD_LINE_READS,
    backend=NEUTRAL,
    time_axis=OWN_TIME,
)

RECIPES["mhd_linear_field_spectrum"] = CallableRecipe(
    builder=_build_mhd_linear_field_spectrum,
    description="Perturbed normal flux amplitude over the mapped (psi_n, m) grid.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)

RECIPES["mhd_linear_spectrum_b_field_perturbed"] = CallableRecipe(
    builder=_build_mhd_linear_spectrum_b_field_perturbed,
    description="Perturbed normal flux amplitude against poloidal harmonic at one surface.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)

RECIPES["mhd_linear_profile_chirikov"] = CallableRecipe(
    builder=_build_mhd_linear_profile_chirikov,
    description="Island-overlap parameter per rational surface, derived from the "
                "mapped spectral field.",
    reads=_mhd_linear_profile_reads("b_field_perturbed.coordinate1"),
    backend=NEUTRAL,
)


RECIPES["mhd_linear_overview_eigenfunction"] = PanelRecipe(
    members=(
        "mhd_linear_profile_displacement",
        "mhd_linear_profile_b_field_perturbed",
    ),
    ncols=2,
    share_x=True,
    suptitle="DCON eigenfunction",
)


# ---------------------------------------------------------------------------
# Eddy-stage vacuum magnetics
# ---------------------------------------------------------------------------

def _vacuum_channels(ods: Any, options: Mapping[str, Any]):
    from vaft.omas.vacuum_magnetics import (
        plasma_free_boundary,
        plasma_window,
        synthetic_vacuum_magnetics,
        DEFAULT_MIN_WALL_AUTHORITY,
        vacuum_magnetics_metrics,
    )

    channels = synthetic_vacuum_magnetics(
        ods,
        per_family=int(options.get("per_family", 2)),
        channels=options.get("channels"),
    )
    timing = plasma_window(ods)
    onset, _boundary_source = plasma_free_boundary(timing)
    ip_time = _array(ods, "magnetics.ip.0.time")
    ip_data = _array(ods, "magnetics.ip.0.data")
    metrics = vacuum_magnetics_metrics(
        channels,
        plasma_onset=onset,
        plasma_current=(
            None if ip_time is None or ip_data is None else (ip_time, ip_data)
        ),
        # The same threshold the residual figure draws its band at, so the
        # markers and the Delta-t annotations describe the band the reader sees.
        sigma=float(options.get("sigma", 5.0)),
        min_wall_authority=float(
            options.get("min_wall_authority", DEFAULT_MIN_WALL_AUTHORITY)
        ),
        timing=timing,
    )
    return channels, metrics


def _vacuum_suptitle(ods: Any, metrics: Mapping[str, Any], headline: str) -> str:
    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    summary = metrics["summary"]
    scored = summary["scored"]
    return (
        f"{headline} — shot {pulse}\n"
        f"{summary['channel_count']} channels, median eddy improvement "
        f"{summary['median_improvement']:.2f} (worst {summary['min_improvement']:.2f}); "
        f"worst where the wall reaches {scored['improvement']['min']:.2f} "
        f"({scored['count']} channels, authority ≥ {scored['min_wall_authority']:.2f})"
    )


def _channel_position(channel: Any) -> str:
    """Where a magnetic channel sits, short enough to head a narrow panel.

    The instrument prefix is the same on every channel of a family and the
    family name repeats the word "flux loop" the channel name already carries,
    so a panel title that keeps both spends its width saying nothing and
    collides with its neighbour's.  What a reader needs from it is which side
    of the machine the channel is on.
    """
    name = channel_short_name(channel.name)
    family = str(channel.family).replace("_flux_loop", "").replace("_", " ")
    return f"{name} · {family}" if family else name


#: The instrument prefixes a magnetic channel name repeats on every channel of
#: its kind; :func:`channel_short_name` drops them.
CHANNEL_NAME_PREFIXES = ("MagneticFieldProbe_", "Flux Loop - ")


def channel_short_name(name: Any) -> str:
    """A magnetic channel's name without its instrument prefix (:data:`CHANNEL_NAME_PREFIXES`)."""
    name = str(name)
    for prefix in CHANNEL_NAME_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _build_magnetics_vacuum(ods: Any, **options: Any) -> Panels:
    channels, metrics = _vacuum_channels(ods, options)
    # The per-channel improvement used to head each panel; the summary in the
    # suptitle carries the distribution, and the panel titles carry position.
    panels = []
    for channel in channels:
        panels.append(
            LineSeries(
                series=(
                    Series(x=channel.time, y=channel.measured, label="measured",
                           style={"lw": 1.8}),
                    Series(x=channel.time, y=channel.coil, label="coil",
                           style={"lw": 1.2, "linestyle": "--"}),
                    Series(x=channel.time, y=channel.coil_eddy, label="coil+eddy",
                           style={"lw": 1.2}),
                ),
                x_label="time",
                x_unit="s",
                y_label=channel.unit,
                title=_channel_position(channel),
            )
        )
    return Panels(
        models=tuple(panels),
        ncols=3,
        share_x=True,
        share_legend=True,
        suptitle=_vacuum_suptitle(ods, metrics, "Synthetic vacuum magnetics"),
    )


def _onset_marker(time, values, onset: float, label: str, style: Mapping[str, Any]):
    """A vertical marker at ``onset``, spanning the panel's own value range."""
    if not np.isfinite(onset):
        return None
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    low, high = float(np.min(finite)), float(np.max(finite))
    if low == high:
        low, high = low - 1.0, high + 1.0
    return Series(
        x=np.array([onset, onset]), y=np.array([low, high]), label=label,
        style=dict(style),
    )


def _build_magnetics_plasma_residual(ods: Any, **options: Any) -> Panels:
    channels, metrics = _vacuum_channels(ods, options)
    rows = {(row["kind"], row["index"]): row for row in metrics["channels"]}
    sigma = float(options.get("sigma", 5.0))
    plasma_onset = float(metrics["plasma_onset"])
    current_onset = float(metrics["plasma_current_onset"])

    panels: list[Any] = []
    ip_time = _array(ods, "magnetics.ip.0.time")
    ip_data = _array(ods, "magnetics.ip.0.data")
    if ip_time is not None and ip_data is not None:
        ip_series = [Series(x=ip_time, y=ip_data * 1e-3, label="Ip", style={"lw": 1.8})]
        marker = _onset_marker(
            ip_time, ip_data * 1e-3, current_onset, "Ip onset",
            {"linestyle": "--", "color": "emphasis:strong", "lw": 1.0},
        )
        if marker is not None:
            ip_series.append(marker)
        panels.append(
            LineSeries(
                series=tuple(ip_series),
                x_label="time", x_unit="s", y_label="kA",
                title=f"Plasma current — onset {current_onset * 1e3:.1f} ms",
            )
        )

    for channel in channels:
        row = rows[(channel.kind, channel.index)]
        window = channel.time < plasma_onset
        residual = channel.residual
        reference = residual[window]
        baseline, noise = noise_band(reference)
        if not reference.size:
            baseline, noise = 0.0, 0.0
        band = sigma * noise
        series = [
            Series(x=channel.time, y=residual, label="residual", style={"lw": 1.4}),
            Series(
                x=channel.time,
                y=np.full(channel.time.size, baseline + band),
                label=f"±{sigma:g}σ pre-plasma",
                style={"lw": 0.9, "linestyle": ":", "color": "emphasis:low"},
            ),
            Series(
                x=channel.time,
                y=np.full(channel.time.size, baseline - band),
                label="",
                style={"lw": 0.9, "linestyle": ":", "color": "emphasis:low"},
            ),
        ]
        for onset, name, color in (
            (current_onset, "Ip onset", "0.35"),
            (row["residual_onset"], "residual onset", "tab:red"),
        ):
            marker = _onset_marker(
                channel.time, residual, onset, name,
                {"linestyle": "--", "color": color, "lw": 1.0},
            )
            if marker is not None:
                series.append(marker)
        delta = row["onset_delta"]
        timing = "no onset" if not np.isfinite(delta) else f"Δt {delta * 1e3:+.1f} ms"
        panels.append(
            LineSeries(
                series=tuple(series),
                x_label="time", x_unit="s", y_label=channel.unit,
                title=f"{_channel_position(channel)}\n{timing}",
            )
        )

    return Panels(
        models=tuple(panels),
        ncols=3,
        share_x=True,
        share_legend=True,
        suptitle=_vacuum_suptitle(ods, metrics, "Plasma residual after coil+eddy"),
    )


RECIPES["magnetics_overview_vacuum"] = CallableRecipe(
    builder=_build_magnetics_vacuum,
    description="Measured, coil-only and coil+eddy synthetic magnetics per channel.",
    reads=("pf_active", "pf_passive", "em_coupling", "magnetics", "wall", "tf", *_ONSET_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.vacuum_magnetics.synthetic_vacuum_magnetics deep-copies the ODS',
)
RECIPES["magnetics_overview_plasma_residual"] = CallableRecipe(
    builder=_build_magnetics_plasma_residual,
    description="Plasma residual left by the coil+eddy synthetic vacuum response.",
    reads=("pf_active", "pf_passive", "em_coupling", "magnetics", "wall", "tf", *_ONSET_READS),
    backend=OMAS_BOUND,
    reason='vaft.omas.vacuum_magnetics.synthetic_vacuum_magnetics deep-copies the ODS',
)


# ---------------------------------------------------------------------------
# Plasma-free vacuum benchmark scores
# ---------------------------------------------------------------------------
#
# The eddy-stage vacuum figures above draw one shot's waveforms; these views
# draw the benchmark's per-channel *scores* (vaft.validation.vacuum_benchmark),
# and the aggregate table in vaft.plot.backend.tables compares them across shots.  The
# benchmark states no threshold and no verdict, so neither do the views: the
# zero line on the improvement panel is the point where the wall term adds
# nothing, a reference and not a pass mark.

#: The views that run :func:`vaft.validation.vacuum_benchmark.run_benchmark_case`.
VACUUM_BENCHMARK_PLOTS = frozenset({
    "magnetics_overview_vacuum_benchmark",
    "magnetics_table_vacuum_benchmark",
    "magnetics_table_vacuum_benchmark_aggregate",
})

#: The benchmark's own knobs, taken only by :data:`VACUUM_BENCHMARK_PLOTS`
#: (``per_family=`` is shared with the eddy-stage vacuum figures).
VACUUM_BENCHMARK_OPTIONS = ("resistance_scale", "n_tau")

#: What a benchmark case reads: the PF and passive-loop circuits and their
#: coupling, the magnetics it scores, the wall and TF the static model and the
#: forward response read, the data entry, and the plasma-timing inputs (the UV
#: lines and the summary's time convention) the plasma-free interval is cut
#: at.  ``run_benchmark_case`` deep-copies whatever it is given, so the views
#: hand it a private copy of just these IDS (:func:`_isolated_copy`), and
#: declare them whole.
_VACUUM_BENCHMARK_ROOTS = (
    "pf_active", "pf_passive", "em_coupling", "magnetics", "wall", "tf",
    "dataset_description", "spectrometer_uv", "summary",
)
_VACUUM_BENCHMARK_READS = (*_VACUUM_BENCHMARK_ROOTS, *_ONSET_READS)

#: The three per-channel scores, as the benchmark's metrics name them.
VACUUM_BENCHMARK_SCORES = ("improvement", "normalized_residual", "correlation")


def _positive_option(
    options: Mapping[str, Any], key: str, default: float, *, allow_zero: bool = False
) -> float:
    value = options.get(key)
    if value is None:
        return float(default)
    wanted = "a non-negative number" if allow_zero else "a positive number"
    if isinstance(value, bool):
        raise ValueError(f"{key}= takes {wanted}; got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}= takes {wanted}; got {value!r}") from None
    if not np.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        raise ValueError(f"{key}= takes {wanted}; got {value!r}")
    return number


def _per_family_option(value: Any) -> int | None:
    """``per_family=``: ``None``, or a positive whole count (``2`` or ``2.0``)."""
    if value is None:
        return None
    refused = ValueError(
        f"per_family= takes a positive channel count per family, or None for every "
        f"usable channel; got {value!r}"
    )
    if isinstance(value, bool):
        raise refused
    if isinstance(value, (int, np.integer)):
        count = int(value)
    elif isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        count = int(value)
    else:
        raise refused
    if count < 1:
        raise refused
    return count


def vacuum_benchmark_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The :func:`~vaft.validation.vacuum_benchmark.run_benchmark_case` keywords a view passes on.

    ``per_family`` (``None``: every usable channel, the benchmark's default; or
    a positive whole count per family, an integral float such as ``2.0``
    included), ``resistance_scale`` (positive) and ``n_tau`` (non-negative:
    ``0`` opens the validation window with the solver input, as
    ``run_benchmark_case`` allows); each is type-checked here so a wrong value
    is refused by name, not deep inside the solver.
    """
    from vaft.validation.vacuum_benchmark import DEFAULT_HISTORY_TIME_CONSTANTS

    return {
        "per_family": _per_family_option(options.get("per_family")),
        "resistance_scale": _positive_option(options, "resistance_scale", 1.0),
        "n_tau": _positive_option(
            options, "n_tau", DEFAULT_HISTORY_TIME_CONSTANTS, allow_zero=True
        ),
    }


def _pulse_number(ods: Any) -> int | None:
    pulse = _get(ods, "dataset_description.data_entry.pulse")
    try:
        number = int(pulse)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _vest_machine_era(shot: int | None) -> str | None:
    """The VEST machine era of ``shot`` (``vaft.omas.vest_upstream``), or ``None``."""
    if shot is None:
        return None
    from vaft.omas.vest_upstream import machine_era_for_shot

    try:
        return machine_era_for_shot(shot).name
    except ValueError:
        return None


def vacuum_benchmark_case(ods: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """One benchmark case of ``ods``, labelled by its data entry's pulse.

    :func:`~vaft.validation.vacuum_benchmark.run_benchmark_case` unchanged,
    with ``shot`` the stored pulse and ``machine_era`` the VEST era that pulse
    falls in (``None`` for an ODS without a pulse).  A shot that cannot supply
    a plasma-free case raises :class:`~vaft.validation.vacuum_benchmark.BenchmarkError`.
    """
    from vaft.validation.vacuum_benchmark import run_benchmark_case

    keywords = vacuum_benchmark_options(options)
    shot = _pulse_number(ods)
    # The benchmark deep-copies its argument whole; a copy of only the IDS it
    # reads keeps that copy (and the reads) to those.
    private = _isolated_copy(ods, _VACUUM_BENCHMARK_ROOTS)
    return run_benchmark_case(private, shot=shot, machine_era=_vest_machine_era(shot), **keywords)


def benchmark_channel_status(row: Mapping[str, Any], flagged: Iterable[str]) -> str:
    """``evaluated``, ``flagged`` or ``excluded`` for one ``metrics.channels`` row.

    ``flagged`` is evaluated but named in the case's ``channels.flagged`` (it
    contradicts its own probe array) and so kept out of the scored spread;
    ``excluded`` had too few usable samples to be scored at all.
    """
    if row.get("status") != "evaluated":
        return "excluded"
    return "flagged" if row["name"] in set(flagged) else "evaluated"


def _ms(value: Any) -> str:
    try:
        return f"{float(value) * 1e3:.1f}"
    except (TypeError, ValueError):
        return "—"


def vacuum_benchmark_window_text(case: Mapping[str, Any]) -> str:
    """The case's windows: validation inside solver input, in ms."""
    validation = case["validation_window"]
    solver = case["solver_input_window"]
    return (
        f"validation {_ms(validation[0])}–{_ms(validation[1])} ms inside solver input "
        f"{_ms(solver[0])}–{_ms(solver[1])} ms"
    )


def _benchmark_excluded_text(case: Mapping[str, Any], limit: int = 4) -> str:
    names = [channel_short_name(entry["channel"]) for entry in case["channels"]["excluded"]]
    if not names:
        return "excluded: none"
    shown = ", ".join(names[:limit])
    more = f" (+{len(names) - limit} more)" if len(names) > limit else ""
    return f"excluded (not plotted): {shown}{more}"


def _build_magnetics_vacuum_benchmark(ods: Any, **options: Any) -> Panels:
    case = vacuum_benchmark_case(ods, options)
    rows = case["metrics"]["channels"]
    if not rows:
        raise ValueError("the benchmark case holds no magnetic channel to score")
    flagged = {entry["channel"] for entry in case["channels"]["flagged"]}
    statuses = [benchmark_channel_status(row, flagged) for row in rows]
    families = list(dict.fromkeys(str(row["family"]) for row in rows))
    positions = np.arange(1, len(rows) + 1, dtype=float)
    x_label = "channel # (benchmark order, grouped by family)"
    titles = {
        "improvement": (
            "eddy improvement", "1 − RMS(measured − (coil+eddy)) / RMS(measured − coil)"
        ),
        "normalized_residual": ("normalized residual", "RMS(residual) / range(measured)"),
        "correlation": ("correlation", "measured vs coil+eddy"),
    }

    panels = []
    for key in VACUUM_BENCHMARK_SCORES:
        values = np.array([float(row.get(key, np.nan)) for row in rows], dtype=float)
        series = []
        if key == "improvement":
            series.append(Series(
                x=np.array([0.5, len(rows) + 0.5]), y=np.zeros(2),
                label="0: the wall term adds nothing (reference)",
                style={"linestyle": "--", "color": "emphasis:low", "lw": 0.9},
            ))
        for colour, family in enumerate(families):
            members = [
                index for index, (row, status) in enumerate(zip(rows, statuses))
                if str(row["family"]) == family and status == "evaluated"
            ]
            if not members:
                continue
            series.append(Series(
                x=positions[members], y=values[members], label=family.replace("_", " "),
                style={"color": palette(colour % 6), "marker": "o", "markersize": 4,
                       "linestyle": "none"},
            ))
        marked = [index for index, status in enumerate(statuses) if status == "flagged"]
        if marked:
            series.append(Series(
                x=positions[marked], y=values[marked], label="flagged (array contradiction)",
                style={"color": "emphasis:strong", "marker": "D", "markersize": 6,
                       "linestyle": "none", "markerfacecolor": "none",
                       "markeredgecolor": "emphasis:strong", "markeredgewidth": 1.2},
            ))
        name, formula = titles[key]
        panels.append(LineSeries(
            series=tuple(series), x_label=x_label, y_label=name,
            title=f"{name}: {formula}",
        ))

    pulse = _get(ods, "dataset_description.data_entry.pulse", "")
    scored = case["metrics"]["summary"]["scored"]
    drive = case["coil_drive"]
    solver = case["solver"]
    fraction = drive.get("coil_drive_fraction")
    fraction_text = "—" if fraction is None else f"{fraction:.2f}"
    driven = "driven" if drive.get("sufficiently_driven") else "NOT sufficiently driven"
    history = "met" if solver.get("sufficient") else "NOT met"
    validation, solver_window = case["validation_window"], case["solver_input_window"]
    suptitle = "\n".join((
        f"Vacuum benchmark — shot {pulse} ({case['case_type']}, resistance "
        f"×{case['static_model']['resistance_scale']:g})",
        f"validation {_ms(validation[0])}–{_ms(validation[1])} ms in solver input "
        f"{_ms(solver_window[0])}–{_ms(solver_window[1])} ms",
        f"scored medians ({scored['count']} ch.; flagged, undefined wall authority out): "
        f"improvement "
        f"{scored['improvement']['median']:.2f}, norm. residual "
        f"{scored['normalized_residual']['median']:.3f}, correlation "
        f"{scored['correlation']['median']:.3f}",
        f"{len(flagged)} flagged; {_benchmark_excluded_text(case)}; coil drive {fraction_text} "
        f"({driven}); history {_ms(solver.get('available_history'))}/"
        f"{_ms(solver.get('required_history'))} ms ({history})",
    ))
    # The three panels stacked; the fourth row holds the one legend they
    # share (the families and the flagged marker are the same in each).
    return Panels(
        models=tuple(panels),
        nrows=4,
        ncols=1,
        share_x=True,
        share_legend=True,
        suptitle=suptitle,
    )


RECIPES["magnetics_overview_vacuum_benchmark"] = CallableRecipe(
    builder=_build_magnetics_vacuum_benchmark,
    description="Per-channel scores of the plasma-free vacuum benchmark: eddy improvement, "
                "normalized residual and correlation, by family, flagged probes marked.",
    reads=_VACUUM_BENCHMARK_READS,
    backend=OMAS_BOUND,
    reason=(
        "vaft.validation.vacuum_benchmark.run_benchmark_case deep-copies the ODS and "
        "re-solves the passive-wall currents from the PF currents alone"
    ),
)


def _chease_comparison_metrics(ods: Any) -> dict[str, dict[str, float]]:
    """The per-time-slice `comparison_metrics` embedded by `generate_chease_ods.py`.

    Lives on `equilibrium.code.parameters` as a JSON blob, because CHEASE's
    refinement-vs-input comparison needs the *input* g-file too, which the
    refined ODS otherwise never carries.
    """
    raw = _get(ods, "equilibrium.code.parameters")
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return payload.get("comparison_metrics", {}) or {}


def _build_chease_refinement_summary(ods: Any, **options: Any) -> Panels:
    """How far CHEASE moved each profile and the boundary, slice by slice."""
    count = _require_slices(ods)
    times = _slice_times(ods)
    comparison = _chease_comparison_metrics(ods)
    if not comparison:
        raise ValueError(
            "no CHEASE comparison_metrics embedded in equilibrium.code.parameters; "
            "the refined ODS carries no refinement-vs-input comparison to plot"
        )

    def series_for(key: str, label: str) -> Series | None:
        values = np.array(
            [comparison.get(str(index), {}).get(key, np.nan) for index in range(count)],
            dtype=float,
        )
        if not np.isfinite(values).any():
            return None
        return Series(x=times, y=values, label=label, style={"marker": "."})

    panels: list[Any] = []

    profile_series = [
        series
        for series in (
            series_for("q_rms_rel", "q"),
            series_for("pressure_rms_rel", "pressure"),
            series_for("pprime_rms_rel", "p′"),
            series_for("ffprim_rms_rel", "FF′"),
        )
        if series is not None
    ]
    if profile_series:
        panels.append(
            LineSeries(
                series=tuple(profile_series),
                x_label="time",
                x_unit="s",
                y_label="RMS-relative change",
                title="Profile change from refinement",
            )
        )

    boundary_series = [
        series
        for series in (
            series_for("boundary_r_rms", "R"),
            series_for("boundary_z_rms", "Z"),
            series_for("boundary_rz_rms", "R,Z"),
        )
        if series is not None
    ]
    if boundary_series:
        panels.append(
            LineSeries(
                series=tuple(boundary_series),
                x_label="time",
                x_unit="s",
                y_label="boundary RMS change [m]",
                title="Boundary displacement from refinement",
            )
        )

    psi_series = [
        series
        for series in (
            series_for("psi_axis_abs_diff", "ψ axis"),
            series_for("psi_boundary_abs_diff", "ψ boundary"),
        )
        if series is not None
    ]
    if psi_series:
        panels.append(
            LineSeries(
                series=tuple(psi_series),
                x_label="time",
                x_unit="s",
                y_label="|Δψ| [Wb]",
                title="Flux normalization shift",
            )
        )

    current_series = series_for("current_rel_diff", "Ip")
    if current_series is not None:
        panels.append(
            LineSeries(
                series=(current_series,),
                x_label="time",
                x_unit="s",
                y_label="relative Ip change",
                title="Plasma current self-consistency",
            )
        )

    if not panels:
        raise ValueError("CHEASE comparison_metrics carried no finite values to plot")

    return Panels(
        models=tuple(panels), ncols=2, share_x=True, suptitle="CHEASE refinement summary"
    )


def _build_chease_profile_validity(ods: Any, **options: Any) -> Panels:
    """q0/q95, q-monotonicity and pressure positivity of the refined equilibrium.

    Unlike the refinement summary, every value here is read straight off the
    refined time slices themselves -- no input-side comparison is needed to
    ask whether the *result* is physically sound.
    """
    count = _require_slices(ods)
    times = _slice_times(ods)

    q0 = np.array(
        [_scalar(_get(ods, f"equilibrium.time_slice.{i}.global_quantities.q_axis", np.nan)) for i in range(count)]
    )
    q95 = np.array(
        [_scalar(_get(ods, f"equilibrium.time_slice.{i}.global_quantities.q_95", np.nan)) for i in range(count)]
    )

    panels: list[Any] = []
    q_series = [
        Series(x=times, y=values, label=label, style={"marker": "."})
        for values, label in ((q0, "q0"), (q95, "q95"))
        if np.isfinite(values).any()
    ]
    if q_series:
        panels.append(
            LineSeries(
                series=tuple(q_series),
                x_label="time",
                x_unit="s",
                y_label="q",
                title="Core and edge safety factor",
            )
        )

    monotonic_flags = np.empty(count, dtype=float)
    pressure_flags = np.empty(count, dtype=float)
    for index in range(count):
        q = np.asarray(_get(ods, f"equilibrium.time_slice.{index}.profiles_1d.q", []), dtype=float)
        pressure = np.asarray(
            _get(ods, f"equilibrium.time_slice.{index}.profiles_1d.pressure", []), dtype=float
        )
        diffs = np.diff(q)
        monotonic_flags[index] = float(diffs.size == 0 or np.all(diffs >= 0) or np.all(diffs <= 0))
        pressure_flags[index] = float(pressure.size == 0 or np.all(pressure >= 0))

    panels.append(
        LineSeries(
            series=(
                Series(
                    x=times, y=monotonic_flags, label="q monotonic",
                    style={"marker": "o", "linestyle": "none"},
                ),
                Series(
                    x=times, y=pressure_flags, label="pressure ≥ 0",
                    style={"marker": "x", "linestyle": "none"},
                ),
            ),
            x_label="time",
            x_unit="s",
            y_label="1 = ok, 0 = flagged",
            y_limits=(-0.05, 1.05),
            title="Physical-validity flags",
        )
    )

    return Panels(
        models=tuple(panels), ncols=1, share_x=True, suptitle="CHEASE refined-profile validity"
    )


RECIPES["chease_overview_refinement_summary"] = CallableRecipe(
    builder=_build_chease_refinement_summary,
    description="Profile and boundary RMS change from refinement, slice by slice.",
    reads=("equilibrium.code.parameters", "equilibrium.code.library.{i}.name", "equilibrium.time", "equilibrium.time_slice.{i}.time"),
    backend=NEUTRAL,
)
RECIPES["chease_overview_profile_validity"] = CallableRecipe(
    builder=_build_chease_profile_validity,
    description="q0/q95, q-monotonicity and pressure positivity of the refined equilibrium.",
    reads=("equilibrium.code.library.{i}.name", "equilibrium.time", "equilibrium.time_slice.{i}.time", "equilibrium.time_slice.{i}.global_quantities.q_axis", "equilibrium.time_slice.{i}.global_quantities.q_95", "equilibrium.time_slice.{i}.profiles_1d.q", "equilibrium.time_slice.{i}.profiles_1d.pressure"),
    backend=NEUTRAL,
)


# ---------------------------------------------------------------------------
# Measured kinetic points against their fit, on a flux coordinate
# ---------------------------------------------------------------------------

#: The coordinates a profile-fit view is drawn against: the three flux radii
#: the mappers produce, and the channel's own major radius.
PROFILE_FIT_COORDINATES = ("psi_norm", "rho_tor_norm", "rho_pol_norm", "r_major")

_FIT_COORDINATE_SYMBOLS = {"psi_norm": "ψ_N", "rho_tor_norm": "ρ_N", "rho_pol_norm": "√ψ_N"}

_PROFILE_FIT_COORDINATE_LABELS = {
    "psi_norm": r"Normalized Poloidal Flux $\psi_N$",
    "rho_tor_norm": r"Normalized Toroidal Flux Radius $\rho_N$",
    "rho_pol_norm": r"Normalized Poloidal Flux Radius $\sqrt{\psi_N}$",
    "r_major": "Major Radius R [m]",
}

#: ``field=`` of each profile-fit view: FitReport key, heading, canonical unit.
PROFILE_FIT_FIELDS: dict[str, dict[str, tuple[str, str]]] = {
    "thomson_scattering_profile_fit": {
        "te": ("t_e", "T_e", "eV"),
        "ne": ("n_e", "n_e", "m^-3"),
    },
    "charge_exchange_profile_fit": {
        "ti": ("t_i", "T_i", "eV"),
        "vphi": ("velocity_tor", "V_phi", "m/s"),
    },
}

_PROFILE_FIT_DIAGNOSTIC = {
    "thomson_scattering_profile_fit": "thomson_scattering",
    "charge_exchange_profile_fit": "charge_exchange",
}


def _equilibrium_slice_for(source: Any, target: float) -> tuple[Any, float | None, str]:
    """``(equilibrium, slice time, description)`` of the slice of ``source`` nearest ``target``.

    A GEQDSK, a path or a mapping is one instant and is handed over as it is;
    an ODS gives its slice nearest ``target`` -- converted to a GEQDSK when it
    is not the first, because the mappers read slice 0 of an ODS.
    """
    import os

    from vaft.data.eqdsk import read_geqdsk

    from vaft.process.profile import _equilibrium_slice_at_time

    if isinstance(source, (str, os.PathLike)):
        return read_geqdsk(source), None, os.path.basename(str(source))
    count = _count(source, "equilibrium.time_slice") if hasattr(source, "keys") else 0
    if not count:
        return source, None, "given equilibrium"
    try:
        # the same time pairing the public mappers apply with time=
        equilibrium, index, when = _equilibrium_slice_at_time(source, target)
    except ValueError:
        # equilibrium.time is absent or shorter than the slices: the mappers
        # refuse, but the slices' own time leaves still pair one by time.
        # Falling back to slice 0 by position would map every profile through
        # the first equilibrium silently, however far it is from target.
        from vaft.process.profile import _single_slice_ods

        times = slice_times(source, "equilibrium.time_slice")
        stored = np.flatnonzero(np.isfinite(times))
        if stored.size == 0:
            return source, None, "slice 0 (no equilibrium time)"
        index = int(stored[int(np.argmin(np.abs(times[stored] - float(target))))])
        equilibrium = source if index == 0 else _single_slice_ods(source, index)
        when = float(times[index])
    return equilibrium, when, f"slice {index}"


def _profile_fit_equilibria(ods: Any, option: Any) -> list[tuple[str, Any]]:
    """The ``(name, source)`` equilibria a profile fit is mapped through."""
    if option is None:
        if not _count(ods, "equilibrium.time_slice"):
            raise ValueError(
                "this ODS carries no equilibrium to map the channels through; "
                "pass equilibrium= an ODS, a GEQDSK or a path to one"
            )
        return [("", ods)]
    if isinstance(option, Mapping) and not hasattr(option, "location"):
        # a plain {name: equilibrium} mapping -- not an ODS, which is also a mapping
        from omas import ODS

        if not isinstance(option, ODS) and not _is_single_equilibrium_mapping(option):
            return [(str(name), source) for name, source in option.items()]
    return [("", option)]


# Keys that make a plain mapping one equilibrium (a GEQDSK read into a dict, or
# an ODS dumped to one) rather than a {name: equilibrium} collection.
_EQUILIBRIUM_MAPPING_KEYS = frozenset({
    "PSIRZ", "psirz", "NW", "nw", "NH", "nh", "SIMAG", "simag", "SIBRY", "sibry",
    "RMAXIS", "rmaxis",
})


def _is_single_equilibrium_mapping(option: Mapping) -> bool:
    try:
        keys = set(option.keys())
    except Exception:  # noqa: BLE001 -- an exotic mapping is left to the {name: eq} reading
        return False
    if keys & _EQUILIBRIUM_MAPPING_KEYS:
        return True
    # an ODS dumped to a dict: {"equilibrium": {"time_slice": ...}, ...}
    ids = option.get("equilibrium") if "equilibrium" in keys else None
    return isinstance(ids, Mapping) and "time_slice" in ids


def _chord_positions(ods: Any, diagnostic: str, time_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Every channel's ``(R, Z)``: static for Thomson, sampled at the time for CX."""
    count = _count(ods, f"{diagnostic}.channel")
    r = np.full(count, np.nan)
    z = np.full(count, np.nan)
    for index in range(count):
        for coordinate, out in (("r", r), ("z", z)):
            base = f"{diagnostic}.channel.{index}.position.{coordinate}"
            value = _get(ods, base)
            if value is None or hasattr(value, "keys"):
                value = _array(ods, f"{base}.data")
            array = np.asarray(value, dtype=float).reshape(-1) if value is not None else np.array([])
            if array.size:
                out[index] = array[min(time_index, array.size - 1)] if array.size > 1 else array[0]
    return r, z


def _chord_curve(report: Any, equilibrium: Any, r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fitted flux function along the channels' own chord, against R."""
    from vaft.process.profile import equilibrium_mapping_points

    finite = np.isfinite(r) & np.isfinite(z)
    if finite.sum() < 2:
        return np.array([]), np.array([])
    order = np.argsort(r[finite])
    r_sorted, z_sorted = r[finite][order], z[finite][order]
    dense_r = np.linspace(r_sorted[0], r_sorted[-1], 200)
    dense_z = np.interp(dense_r, r_sorted, z_sorted)
    mapped = equilibrium_mapping_points(equilibrium, dense_r, dense_z)
    x = mapped.select(report.coordinate)
    y = np.full(dense_r.shape, np.nan)
    inside = np.isfinite(x)
    if inside.any():
        y[inside] = np.asarray(report.function(x[inside]), dtype=float).reshape(-1)
    return dense_r, y


def _build_profile_fit(entries: Sequence[tuple[str, Any]], *, _plot_name: str, **options: Any) -> Profile1D:
    """Measured channels with error bars, refused channels hollow, and the fit through them."""
    from vaft.process.profile import (
        compare_flux_mapping,
        profile_fit_report_charge_exchange,
        profile_fit_report_thomson_scattering,
    )

    fields = PROFILE_FIT_FIELDS[_plot_name]
    diagnostic = _PROFILE_FIT_DIAGNOSTIC[_plot_name]
    field_name = options.get("field") or next(iter(fields))
    if field_name not in fields:
        raise ValueError(f"field must be one of {', '.join(fields)}; got {field_name!r}")
    key, heading, unit = fields[field_name]
    coordinate = options.get("coordinate") or "psi_norm"
    if coordinate not in PROFILE_FIT_COORDINATES:
        raise ValueError(
            f"coordinate must be one of {', '.join(PROFILE_FIT_COORDINATES)}; got {coordinate!r}"
        )
    method = options.get("fitting_function") or "polynomial"
    order = int(options.get("order") or 3)

    groups = []
    for position, (label, ods) in enumerate(entries):
        times = _array(ods, f"{diagnostic}.time")
        if times is None or not times.size:
            raise ValueError(f"{diagnostic}.time is empty; there is no measurement to fit")
        if options.get("time_index") is not None:
            index = int(options["time_index"])
            if not -times.size <= index < times.size:
                raise ValueError(f"time_index={index} is outside the {times.size} {diagnostic} samples")
            index %= times.size
        elif options.get("time") is not None:
            index = resolve_time_sample(times, options["time"])[0]
        else:
            eq_times = _array(ods, "equilibrium.time")
            target = float(eq_times[0]) if eq_times is not None and eq_times.size else None
            index = resolve_time_sample(times, target)[0]
        when = float(times[index])
        for eq_name, source in _profile_fit_equilibria(ods, options.get("equilibrium")):
            equilibrium, eq_time, eq_text = _equilibrium_slice_for(source, when)
            mapped = compare_flux_mapping(ods, {"eq": equilibrium}, diagnostic=diagnostic)["eq"]
            fit_coordinate = coordinate
            if coordinate == "r_major":
                fit_coordinate = "rho_tor_norm" if mapped.rho_tor_norm is not None else "psi_norm"
            common = dict(uncertainty_option=1, time_tolerance_ms=1e-3, coordinate=fit_coordinate)
            if diagnostic == "thomson_scattering":
                reports = profile_fit_report_thomson_scattering(
                    ods, when * 1e3, mapped, Te_order=order, Ne_order=order,
                    fitting_function_te=method, fitting_function_ne=method, **common,
                )
            else:
                reports = profile_fit_report_charge_exchange(
                    ods, when * 1e3, mapped, Ti_order=order, Vtor_order=order,
                    fitting_function_ti=method, fitting_function_vtor=method, **common,
                )
            groups.append((position, str(label), eq_name, equilibrium, eq_time, eq_text, reports[key], index))

    values = np.concatenate([group[6].value for group in groups])
    display = resolve_display(unit, unit=options.get("yunit"), subject=diagnostic,
                              data=values[np.isfinite(values)] if np.isfinite(values).any() else None)
    scale = display.scale
    several = len(groups) > 1
    series: list[Series] = []
    hidden = 0
    for serial, (position, label, eq_name, equilibrium, eq_time, eq_text, report, index) in enumerate(groups):
        colour = palette(serial)
        name = " ".join(part for part in (label if len(entries) > 1 else "", eq_name) if part)
        prefix = f"{name}: " if name else ""
        if coordinate == "r_major":
            r, z = _chord_positions(entries[position][1], diagnostic, index)
            x_points = r
            curve_x, curve_y = _chord_curve(report, equilibrium, r, z)
            curve_std = None
        else:
            x_points = report.position
            curve_x, curve_y = report.grid, report.curve
            curve_std = report.curve_std
        sigma = np.where(np.isfinite(report.sigma) & (report.sigma > 0), report.sigma, 0.0)
        used = report.used & np.isfinite(x_points)
        refused = ~report.used & np.isfinite(x_points) & np.isfinite(report.value)
        hidden += int(np.count_nonzero(~np.isfinite(x_points) & np.isfinite(report.value)))
        if used.any():
            series.append(Series(
                x=x_points[used], y=report.value[used] * scale, yerr=sigma[used] * scale,
                label=f"{prefix}measured ({int(used.sum())})",
                style={"marker": "o", "linestyle": "none", "color": colour},
            ))
        if refused.any():
            series.append(Series(
                x=x_points[refused], y=report.value[refused] * scale,
                label=f"{prefix}refused ({int(refused.sum())})",
                style={"marker": "o", "linestyle": "none", "markerfacecolor": "none",
                       "markeredgecolor": colour, "color": colour},
            ))
        if curve_x.size:
            reduced = report.reduced_chi_squared
            quality = f"χ²/ν={reduced:.2f}" if np.isfinite(reduced) else f"χ²={report.chi_squared:.2f}"
            series.append(Series(
                x=curve_x, y=curve_y * scale,
                yerr=None if curve_std is None else curve_std * scale,
                label=(f"{prefix}{report.method} fit in {_FIT_COORDINATE_SYMBOLS[report.coordinate]} "
                       f"(k={report.n_parameters:.3g}, ν={report.degrees_of_freedom:.3g}, {quality})"),
                style={"color": colour, "linestyle": "-" if serial == 0 or not several else "--"},
            ))
    first = groups[0]
    when_ms = first[6].time * 1e3
    eq_note = ""
    if first[4] is not None and abs(first[4] - first[6].time) > 5e-4:
        eq_note = f", equilibrium at {first[4] * 1e3:.1f} ms"
    elif first[4] is None and "no equilibrium time" in first[5]:
        # an ODS equilibrium whose slice carries no time: say so rather than
        # let the title imply the instants match
        eq_note = ", equilibrium time unknown"
    outside = f" ({hidden} outside the LCFS)" if hidden and coordinate != "r_major" else ""
    shot = _entry_shot(entries)
    title = options.get("title") or (
        f"{heading} at {when_ms:.1f} ms{eq_note}{outside}" + (f" #{shot}" if shot else "")
    )
    return Profile1D(
        series=tuple(series),
        coordinate_label=_PROFILE_FIT_COORDINATE_LABELS[coordinate],
        y_label=heading,
        y_unit=display.unit,
        title=title,
        x_limits=None if coordinate == "r_major" else (0.0, 1.0),
        display=display,
    )


_PROFILE_FIT_READS = {
    "thomson_scattering": (
        "thomson_scattering.time",
        "thomson_scattering.channel.{i}.position.r", "thomson_scattering.channel.{i}.position.z",
        "thomson_scattering.channel.{i}.t_e.data", "thomson_scattering.channel.{i}.t_e.data_error_upper",
        "thomson_scattering.channel.{i}.n_e.data", "thomson_scattering.channel.{i}.n_e.data_error_upper",
    ),
    "charge_exchange": (
        "charge_exchange.time",
        "charge_exchange.channel.{i}.position.r.data", "charge_exchange.channel.{i}.position.z.data",
        "charge_exchange.channel.{i}.ion.{j}.t_i.data", "charge_exchange.channel.{i}.ion.{j}.t_i.data_error_upper",
        "charge_exchange.channel.{i}.ion.{j}.velocity_tor.data",
        "charge_exchange.channel.{i}.ion.{j}.velocity_tor.data_error_upper",
    ),
}
_PROFILE_FIT_EQUILIBRIUM_READS = (
    "equilibrium.time", "equilibrium.time_slice.{i}.time",
    "equilibrium.time_slice.{i}.profiles_2d.{j}.grid.dim1", "equilibrium.time_slice.{i}.profiles_2d.{j}.grid.dim2",
    "equilibrium.time_slice.{i}.profiles_2d.{j}.psi",
    "equilibrium.time_slice.{i}.global_quantities.psi_axis", "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z",
    "equilibrium.time_slice.{i}.global_quantities.ip",
    "equilibrium.time_slice.{i}.profiles_1d.psi", "equilibrium.time_slice.{i}.profiles_1d.q",
    "equilibrium.time_slice.{i}.profiles_1d.f", "equilibrium.time_slice.{i}.profiles_1d.pressure",
    "equilibrium.time_slice.{i}.boundary.outline.r", "equilibrium.time_slice.{i}.boundary.outline.z",
    "equilibrium.vacuum_toroidal_field.r0", "equilibrium.vacuum_toroidal_field.b0",
    # as_equilibrium, for rho_tor_norm: the convention, the toroidal flux,
    # the source slopes and the limiter it carries onto the record.
    "equilibrium.ids_properties.cocos", "equilibrium.code.parameters",
    "equilibrium.time_slice.{i}.profiles_1d.phi",
    "equilibrium.time_slice.{i}.profiles_1d.dpressure_dpsi",
    "equilibrium.time_slice.{i}.profiles_1d.f_df_dpsi",
    "wall.description_2d.{i}.limiter.unit.{j}.outline.r",
    "wall.description_2d.{i}.limiter.unit.{j}.outline.z",
)

for _name, _diagnostic in _PROFILE_FIT_DIAGNOSTIC.items():
    RECIPES[_name] = CallableRecipe(
        builder=(lambda plot_name: (
            lambda entries, **options: _build_profile_fit(entries, _plot_name=plot_name, **options)
        ))(_name),
        description=(
            "Measured channels with error bars, refused channels hollow, and the fit "
            "through them on a flux coordinate, mapped through the ODS's own or a "
            "given equilibrium."
        ),
        reads=(*_PROFILE_FIT_READS[_diagnostic], *_PROFILE_FIT_EQUILIBRIUM_READS),
        backend=OMAS_BOUND,
        reason=(
            "vaft.process.profile.equilibrium_mapping_* and profile_fitting_* subscript "
            "the ODS with ':' slices and OMAS item access"
        ),
        multi_entry=True,
        coordinates=CoordinateDeclaration("psi_norm", PROFILE_FIT_COORDINATES),
    )
del _name, _diagnostic


from .kinetic_overview import COORDINATES as KINETIC_OVERVIEW_COORDINATES, build_kinetic_overview


def _kinetic_overview_available(ods: Any) -> str | None:
    if any(_count(ods, path) for path in (
        "thomson_scattering.channel", "charge_exchange.channel", "core_profiles.profiles_1d",
        "langmuir_probes.embedded",
    )):
        return None
    return "no local kinetic diagnostic or core profile is present"


RECIPES["kinetic_overview_profiles"] = CallableRecipe(
    builder=build_kinetic_overview,
    description="Measured and fitted local n_e, T_e, T_i and V_phi profiles in four panels.",
    available=_kinetic_overview_available,
    reads=(*_PROFILE_FIT_READS["thomson_scattering"],
           *_PROFILE_FIT_READS["charge_exchange"],
           *_PROFILE_FIT_EQUILIBRIUM_READS,
           "core_profiles.time", "core_profiles.profiles_1d.{i}.grid.psi",
           "core_profiles.profiles_1d.{i}.grid.rho_pol_norm",
           "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
           "core_profiles.profiles_1d.{i}.electrons.density",
           "core_profiles.profiles_1d.{i}.electrons.temperature",
           "core_profiles.profiles_1d.{i}.ion.{j}.temperature",
           "core_profiles.profiles_1d.{i}.ion.{j}.velocity.toroidal",
           "langmuir_probes.embedded.{i}.position.r",
           "langmuir_probes.embedded.{i}.time",
           "langmuir_probes.embedded.{i}.n_e.data",
           "langmuir_probes.embedded.{i}.n_e.validity_timed",
           "langmuir_probes.embedded.{i}.t_e.data",
           "langmuir_probes.embedded.{i}.t_e.validity_timed",
           "dataset_description.ids_properties.comment"),
    backend=OMAS_BOUND,
    reason="vaft.process.profile.equilibrium_mapping_points maps local positions through the input equilibrium",
    coordinates=CoordinateDeclaration("auto", KINETIC_OVERVIEW_COORDINATES),
)


# ---------------------------------------------------------------------------
# One matched kinetic state in four panels
#
# Reads the stored state only: the pipeline-2 stages write the
# composition, T_i and Z_eff into core_profiles, with their evidence roles,
# equilibrium lineage and Z_eff target in the per-quantity *_fit.parameters
# records; the view maps Thomson through
# the selected equilibrium and draws.  No EFIT, fit, OpenADAS or composition call.
# ---------------------------------------------------------------------------

from .kinetic_state import (  # noqa: E402
    COORDINATES as KINETIC_STATE_COORDINATES,
    LAYOUTS as KINETIC_STATE_LAYOUTS,
    STAGES as KINETIC_STATE_STAGES,
    _available as _kinetic_state_available,
    build_kinetic_state,
)

#: Options only ``kinetic_overview_state`` takes (DECLARED_ONLY_OPTIONS).
KINETIC_STATE_OPTIONS = frozenset({"equilibrium_occurrence", "stage", "stages"})
KINETIC_STATE_PLOTS = frozenset({"kinetic_overview_state"})

_KINETIC_STATE_CORE = "core_profiles.profiles_1d.{i}"
RECIPES["kinetic_overview_state"] = CallableRecipe(
    builder=build_kinetic_state,
    description=(
        "One matched kinetic state: equilibrium, electron, ion and kinetic pressure; electron, "
        "main-ion and impurity-ion density; T_e and T_i; Z_eff -- with mapped Thomson points, "
        "each trace labelled by its stored evidence role."
    ),
    available=_kinetic_state_available,
    reads=(*_PROFILE_FIT_READS["thomson_scattering"],
           *_PROFILE_FIT_EQUILIBRIUM_READS,
           "thomson_scattering.ids_properties.homogeneous_time",
           "thomson_scattering.channel.{i}.n_e.time", "thomson_scattering.channel.{i}.t_e.time",
           "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
           "core_profiles.time", f"{_KINETIC_STATE_CORE}.time",
           f"{_KINETIC_STATE_CORE}.grid.rho_tor_norm", f"{_KINETIC_STATE_CORE}.grid.psi",
           f"{_KINETIC_STATE_CORE}.grid.rho_pol_norm",
           f"{_KINETIC_STATE_CORE}.electrons.density",
           f"{_KINETIC_STATE_CORE}.electrons.density_error_upper",
           f"{_KINETIC_STATE_CORE}.electrons.density_fit.parameters",
           f"{_KINETIC_STATE_CORE}.electrons.density_thermal",
           f"{_KINETIC_STATE_CORE}.electrons.density_thermal_error_upper",
           f"{_KINETIC_STATE_CORE}.electrons.temperature",
           f"{_KINETIC_STATE_CORE}.electrons.temperature_error_upper",
           f"{_KINETIC_STATE_CORE}.electrons.temperature_fit.parameters",
           f"{_KINETIC_STATE_CORE}.electrons.pressure",
           f"{_KINETIC_STATE_CORE}.electrons.pressure_error_upper",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.label",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.element.0.z_n",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.density",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.density_fit.parameters",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.state.{{k}}.density",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.pressure",
           f"{_KINETIC_STATE_CORE}.ion.{{j}}.temperature_fit.parameters",
           f"{_KINETIC_STATE_CORE}.t_i_average",
           f"{_KINETIC_STATE_CORE}.t_i_average_fit.parameters",
           f"{_KINETIC_STATE_CORE}.pressure_ion_total",
           f"{_KINETIC_STATE_CORE}.zeff",
           f"{_KINETIC_STATE_CORE}.zeff_fit.parameters",
           "core_profiles.global_quantities.z_eff_resistive"),
    backend=OMAS_BOUND,
    reason="vaft.process.profile.equilibrium_mapping_points maps the Thomson channels through the input equilibrium",
    time_axis=OWN_TIME,
    coordinates=CoordinateDeclaration("rho_tor_norm", KINETIC_STATE_COORDINATES),
    choices={"layout": ChoiceDeclaration("grid", KINETIC_STATE_LAYOUTS)},
    # The inference stages: stage=k cuts the figure; animation=True
    # walks them.  The static call draws the full figure, no stage cut.
    sequence=SequenceDeclaration(
        "stage", tuple(number for number, _ in KINETIC_STATE_STAGES),
        tuple(f"Stage {number}/{len(KINETIC_STATE_STAGES)}: {name}" for number, name in KINETIC_STATE_STAGES),
        label="Inference stage",
        # The small multiples already show every stage at once.
        refused_with={"layout": ("stages",)},
    ),
)


# ---------------------------------------------------------------------------
# Normalized profile gradients with every choice stated
# ---------------------------------------------------------------------------

from vaft.process.profile_gradients import (  # noqa: E402 -- numpy-only, imported with the section
    CONVENTIONS as _GRADIENT_PRESETS,
    RADIAL_COORDINATES as _RADIAL_COORDINATES,
    REFERENCE_LENGTHS as _REFERENCE_LENGTHS,
)

#: ``coordinate=`` and ``gradient_coordinate=`` of a profile gradient view:
#: every coordinate of :data:`vaft.process.profile_gradients.RADIAL_COORDINATES`.
GRADIENT_COORDINATES = tuple(_RADIAL_COORDINATES)
#: ``reference_length=``: :data:`~vaft.process.profile_gradients.REFERENCE_LENGTHS`,
#: with ``None`` -- the dimensional gradient -- spelled ``"none"``.
GRADIENT_REFERENCE_LENGTHS = tuple("none" if name is None else name for name in _REFERENCE_LENGTHS)
#: ``convention=``: the presets of :data:`vaft.process.profile_gradients.CONVENTIONS`.
GRADIENT_CONVENTIONS = tuple(_GRADIENT_PRESETS)

#: What each view differentiates: the leaf under ``profiles_1d.{i}``, the
#: symbol the record and the label use, and the heading.
_GRADIENT_PROFILES: dict[str, tuple[str, str, str]] = {
    "electron_temperature_profile_gradient": ("electrons.temperature", "T_e", "Electron temperature gradient"),
    "electron_density_profile_gradient": ("electrons.density", "n_e", "Electron density gradient"),
    "ion_temperature_profile_gradient": ("ion.{ion}.temperature", "T_i", "Ion temperature gradient"),
}

#: The grids a core profile may be stored on, in the order they are taken:
#: ``grid.psi`` normalized by the matched slice's own axis and boundary flux,
#: which is the map's own ``psi_norm`` by construction; the stored
#: ``sqrt(psi_N)``, which maps to it exactly; and last the stored
#: ``rho_tor_norm``, used only once it is verified (:func:`_verified_rho_tor_grid`).
_GRADIENT_GRIDS = (
    ("psi_norm", "grid.psi"),
    ("rho_pol_norm", "grid.rho_pol_norm"),
    ("rho_tor_norm", "grid.rho_tor_norm"),
)

#: How far a stored ``grid.rho_tor_norm`` may sit from the map's own
#: q-integrated ``rho_tor_norm`` on the same surfaces and still be read as the
#: toroidal-flux radius.  The map's integral phi = int q dpsi inherits the
#: packaged kineticEfit 48224 sample's outlier q[0] (8.07, about 4x its
#: neighbours), which puts it 0.037 from that sample's EFIT-stored grid near the
#: axis; the sqrt(psi_N) proxy of older files is 0.11 or more away.
RHO_TOR_GRID_TOLERANCE = 0.05

#: The view's own defaults: drawn against rho_tor_norm, differentiated along
#: the midplane minor radius and multiplied by a -- a/L, stated, not assumed.
_GRADIENT_DEFAULTS = {"coordinate": "rho_tor_norm", "gradient_coordinate": "r_minor", "reference_length": "a_minor"}

#: The presets a plot option can carry: those that need no run settings.
#: ``gs2``, ``gkw`` and ``gene`` depend on the run's namelist and are reached
#: through :func:`vaft.process.profile_gradients.profile_gradient` with ``metadata=``.
GRADIENT_VIEW_CONVENTIONS = tuple(name for name in GRADIENT_CONVENTIONS if not _GRADIENT_PRESETS[name].required)

#: Gradient coordinates a reference length may normalize (lengths that grow outward).
_OUTWARD_GRADIENT_COORDINATES = ("r_minor", "r_outboard")


def _gradient_available(name: str):
    def available(ods: Any) -> str | None:
        """A stored grid beside the profile, which no single required path says."""
        for index in range(max(_count(ods, "core_profiles.profiles_1d"), 1)):
            base = f"core_profiles.profiles_1d.{index}"
            if any(_array(ods, f"{base}.{leaf}") is not None for _, leaf in _GRADIENT_GRIDS):
                return None
        return "core_profiles.profiles_1d.{i}.grid.psi (or grid.rho_pol_norm, grid.rho_tor_norm)"

    return available


def _choice(options: Mapping[str, Any], key: str, vocabulary: tuple[str, ...], name: str) -> Any:
    value = options.get(key)
    if value is not None and value not in vocabulary:
        raise ValueError(f"{name}: {key} must be one of {', '.join(vocabulary)}; got {value!r}")
    return value


def _edge_trimmed(
    values: np.ndarray, grid: np.ndarray, symbol: str, name: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Drop the unusable samples at the two ends of the profile, and only there.

    ``ln f`` is undefined where ``f <= 0`` and nothing can be done with a
    non-finite sample; a profile that reaches zero at the LCFS loses that
    point.  The ends are named by the grid: the axis side is the end with the
    smaller radial value.  A gap inside the profile would make the three-point
    derivative straddle it, so it is refused.  Returns the kept arrays and the
    record of what was dropped, by side and by cause.
    """
    finite = np.isfinite(values) & np.isfinite(grid)
    good = finite & (values > 0.0)
    if not good.any():
        raise ValueError(f"{name}: {symbol} has no positive finite value; ln {symbol} is undefined")
    first, last = int(np.argmax(good)), int(good.size - 1 - np.argmax(good[::-1]))
    inside = ~good[first:last + 1]
    if inside.any():
        raise ValueError(
            f"{name}: {inside.sum()} sample(s) inside the profile are unusable "
            f"({int(np.count_nonzero(~finite[first:last + 1]))} non-finite, "
            f"{int(np.count_nonzero(finite[first:last + 1] & ~good[first:last + 1]))} with {symbol} <= 0); "
            f"ln {symbol} is undefined there and no value is filled in")

    def dropped(indices: np.ndarray) -> dict[str, int]:
        return {"non_positive": int(np.count_nonzero(finite[indices] & ~good[indices])),
                "non_finite": int(np.count_nonzero(~finite[indices]))}

    start, end = dropped(np.arange(0, first)), dropped(np.arange(last + 1, good.size))
    kept_grid = grid[first:last + 1]
    axis_first = kept_grid.size < 2 or kept_grid[-1] > kept_grid[0]
    record = {
        "axis_side": start if axis_first else end,
        "edge_side": end if axis_first else start,
        "rule": f"samples with {symbol} <= 0 or a non-finite value or grid point, at the ends "
                "of the profile only, are left out; ln f is undefined there",
    }
    return values[first:last + 1], kept_grid, record


def _dropped_note(record: Mapping[str, Any], symbol: str) -> str:
    parts = []
    for side in ("axis_side", "edge_side"):
        counts = record[side]
        for cause, text in (("non_positive", f"with {symbol} <= 0"), ("non_finite", "non-finite")):
            count = counts[cause]
            if count:
                where = "axis-side" if side == "axis_side" else "edge-side"
                parts.append(f"{count} {where} point{'s' if count != 1 else ''} {text}")
    return f", left out: {', '.join(parts)}" if parts else ""


def _verified_rho_tor_grid(
    ods: Any, eq_index: int, grid: np.ndarray, cmap: Any, name: str, grid_path: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``psi_norm`` of each sample of a stored ``grid.rho_tor_norm``, once that grid is verified.

    A stored ``rho_tor_norm`` is the sqrt(psi_N) proxy in files written by
    older mappers, and nothing on the profile says which it is.  It is used
    only when its samples are the equilibrium slice's own surfaces -- equal to
    the slice's stored ``profiles_1d.rho_tor_norm`` -- so that each sample's
    ``psi_norm`` is known exactly; it is then refused when it is the proxy,
    and when it is further than :data:`RHO_TOR_GRID_TOLERANCE` from the map's
    q-integrated ``rho_tor_norm`` on those surfaces.  The profile is then
    differentiated on that exact ``psi_norm``.
    """
    from vaft.data._derived import is_rho_pol_proxy

    stored = _array(ods, f"equilibrium.time_slice.{eq_index}.profiles_1d.rho_tor_norm")
    if stored is None or stored.size != grid.size or not np.allclose(stored, grid, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"{name}: {grid_path} is the only grid, and it is not the matched equilibrium slice's "
            f"own profiles_1d.rho_tor_norm, so it cannot be checked -- neither its flux surfaces nor "
            "whether it is the sqrt(psi_N) proxy; store grid.psi or grid.rho_pol_norm beside it")
    psi_norm = cmap.values("psi_norm")
    if psi_norm.size != grid.size:
        raise ValueError(f"{name}: the map has {psi_norm.size} surfaces and {grid_path} {grid.size} samples")
    if is_rho_pol_proxy(grid, psi_norm):
        raise ValueError(
            f"{name}: {grid_path} is sqrt(psi_N), the rho_pol proxy stored under the toroidal label, "
            "not a toroidal-flux radius; it is refused rather than placed on the wrong surfaces")
    map_rho = cmap.values("rho_tor_norm")
    mismatch = float(np.nanmax(np.abs(map_rho - grid)))
    if not mismatch <= RHO_TOR_GRID_TOLERANCE:
        raise ValueError(
            f"{name}: {grid_path} differs from the map's q-integrated rho_tor_norm by up to "
            f"{mismatch:.3g} (tolerance {RHO_TOR_GRID_TOLERANCE:g}); the two do not describe the "
            "same toroidal-flux radius")
    return psi_norm, {
        "identified_by": f"equal to equilibrium.time_slice.{eq_index}.profiles_1d.rho_tor_norm, so "
                         "each sample's psi_norm is that surface's",
        "proxy": False,
        "max_abs_difference_from_map_rho_tor_norm": mismatch,
        "tolerance": RHO_TOR_GRID_TOLERANCE,
    }


def _build_profile_gradient(ods: Any, *, _plot_name: str, **options: Any) -> Profile1D:
    """``-L d ln f/dx_g`` of one core profile, through the equilibrium slice at its time.

    Every choice is either passed or the view's stated default
    (:data:`_GRADIENT_DEFAULTS`), and the record of
    :func:`vaft.process.profile_gradients.profile_gradient` travels on the
    model's ``metadata``, together with where the profile and its grid were
    read and what was left out.  A ``convention=`` resolves the gradient
    coordinate and the reference length itself, so the view's defaults for
    those two are not applied beside it.  ``reference_length="none"`` is the
    dimensional gradient; an explicit ``reference_length=None`` is refused,
    since in :func:`~vaft.process.profile_gradients.profile_gradient` it means
    that and here it would read as "not passed".  Nothing falls back: an
    equilibrium that is not at the profile's time, a grid the map cannot place
    or that cannot be verified, a preset that needs run settings a plot option
    cannot carry -- each is refused with its reason.
    """
    from vaft.process.atomic import find_time_match_index
    from vaft.process.profile_gradients import UNSET, profile_gradient, radial_coordinate_map
    from vaft.plot.display import RADIAL_COORDINATE_LABELS, gradient_label

    leaf, symbol, heading = _GRADIENT_PROFILES[_plot_name]
    if "reference_length" in options and options["reference_length"] is None:
        raise ValueError(
            f"{_plot_name}: reference_length=None is ambiguous here; pass reference_length='none' "
            "for the dimensional gradient -d ln f/dr, or leave it out for the view's a_minor")
    coordinate = (_choice(options, "coordinate", GRADIENT_COORDINATES, _plot_name)
                  or coordinate_default_for(_plot_name))
    gradient = _choice(options, "gradient_coordinate", GRADIENT_COORDINATES, _plot_name)
    reference = _choice(options, "reference_length", GRADIENT_REFERENCE_LENGTHS, _plot_name)
    convention = _choice(options, "convention", GRADIENT_CONVENTIONS, _plot_name)
    if convention is not None and _GRADIENT_PRESETS[convention].required:
        preset = _GRADIENT_PRESETS[convention]
        raise ValueError(
            f"{_plot_name}: convention={convention!r} depends on the run's "
            f"{', '.join(preset.required)} ({preset.description}), which a plot option cannot "
            "carry; call vaft.process.profile_gradients.profile_gradient(..., "
            f"convention={convention!r}, metadata=...) with the run's settings instead")
    if reference == "L_ref":
        raise ValueError(
            f"{_plot_name}: reference_length='L_ref' needs the run's stated length and definition, "
            "which a plot option cannot carry; call vaft.process.profile_gradients.profile_gradient("
            "..., reference_length='L_ref', metadata={'reference_length': {...}}) instead")
    if convention is None:
        defaulted = reference is None
        gradient = gradient or _GRADIENT_DEFAULTS["gradient_coordinate"]
        reference = reference or _GRADIENT_DEFAULTS["reference_length"]
        if reference != "none" and gradient not in _OUTWARD_GRADIENT_COORDINATES:
            raise ValueError(
                f"{_plot_name}: gradient_coordinate={gradient!r} is not an outward length, so "
                f"reference_length={reference!r}{' (the default)' if defaulted else ''} cannot "
                "normalize it; pass reference_length='none' for -d ln f/d"
                f"{gradient}, or gradient_coordinate='r_minor' or 'r_outboard'")
    gradient_argument = UNSET if gradient is None else gradient
    reference_argument = UNSET if reference is None else (None if reference == "none" else reference)
    ion = options.get("ion_index")
    if ion is not None and "{ion}" not in leaf:
        raise ValueError(f"{_plot_name} takes no ion_index=; it differentiates an electron profile")
    leaf = leaf.replace("{ion}", str(int(ion or 0)))

    count = _count(ods, "core_profiles.profiles_1d")
    index = int(options.get("time_slice") or 0)
    if not 0 <= index < count:
        raise ValueError(f"{_plot_name}: time_slice={index} is outside the {count} core_profiles.profiles_1d")
    base = f"core_profiles.profiles_1d.{index}"
    when = float(slice_times(ods, "core_profiles.profiles_1d")[index])
    if not np.isfinite(when):
        raise ValueError(
            f"{_plot_name}: {base} stores no time, so no equilibrium slice can be matched to it; "
            "a profile and an equilibrium are paired by time, never by position")
    eq_times = slice_times(ods, "equilibrium.time_slice")
    eq_index = find_time_match_index(eq_times, when) if eq_times.size else None
    if eq_index is None:
        raise ValueError(
            f"{_plot_name}: no equilibrium slice at the profile's t = {when:g} s "
            f"(slices at {', '.join(f'{t:g}' for t in eq_times[:6])}{' ...' if eq_times.size > 6 else ''} s)")
    eq_time = float(eq_times[eq_index])

    values = _array(ods, f"{base}.{leaf}")
    if values is None:
        raise ValueError(f"{_plot_name}: {base}.{leaf} is not stored")
    profile_coordinate = grid_path = None
    for candidate, grid_leaf in _GRADIENT_GRIDS:
        grid = _array(ods, f"{base}.{grid_leaf}")
        if grid is not None and grid.size == values.size:
            profile_coordinate, grid_path = candidate, f"{base}.{grid_leaf}"
            break
    if profile_coordinate is None:
        raise ValueError(
            f"{_plot_name}: {base} stores no grid.psi, grid.rho_pol_norm or grid.rho_tor_norm of "
            f"the length of {leaf}")
    grid = np.asarray(grid, dtype=float).reshape(-1)
    cmap = radial_coordinate_map(ods, time=eq_time)
    grid_check: dict[str, Any] | None = None
    if profile_coordinate == "psi_norm":
        axis = _get(ods, f"equilibrium.time_slice.{eq_index}.global_quantities.psi_axis")
        boundary = _get(ods, f"equilibrium.time_slice.{eq_index}.global_quantities.psi_boundary")
        if axis is None or boundary is None or float(axis) == float(boundary):
            raise ValueError(
                f"{_plot_name}: {grid_path} is absolute flux and equilibrium slice {eq_index} has no "
                "distinct psi_axis/psi_boundary to normalize it by")
        grid = (grid - float(axis)) / (float(boundary) - float(axis))
    elif profile_coordinate == "rho_tor_norm":
        grid, grid_check = _verified_rho_tor_grid(ods, eq_index, grid, cmap, _plot_name, grid_path)
        profile_coordinate = "psi_norm"
    values, grid, dropped = _edge_trimmed(np.asarray(values, dtype=float).reshape(-1), grid, symbol, _plot_name)

    result = profile_gradient(
        values, grid, profile_coordinate, equilibrium=cmap, coordinate=coordinate,
        gradient_coordinate=gradient_argument, reference_length=reference_argument,
        convention=convention, quantity=f"{_plot_name.removesuffix('_profile_gradient')}_gradient",
        source_quantity=symbol,
    )
    metadata = {
        **result.metadata,
        "profile_path": f"{base}.{leaf}",
        "profile_grid": grid_path,
        "profile_grid_check": grid_check,
        "profile_time": when,
        "equilibrium_time_slice": int(eq_index),
        "excluded_points": dropped,
    }
    label, unit = gradient_label(metadata)
    display = resolve_display("" if result.unit == "1" else result.unit,
                              subject=_plot_name.removesuffix("_profile_gradient"), quantity="gradient")
    eq_note = f", equilibrium at {eq_time * 1e3:.1f} ms" if abs(eq_time - when) > 5e-4 else ""
    title = options.get("title") or f"{heading} at {when * 1e3:.1f} ms{eq_note}{_dropped_note(dropped, symbol)}"
    return Profile1D(
        series=(Series(x=result.coordinate, y=result.values, label=label),),
        coordinate_label=RADIAL_COORDINATE_LABELS[coordinate],
        y_label=label,
        y_unit=display.unit if unit else "",
        title=title,
        display=display,
        metadata=metadata,
    )


#: Everything the gradient builder and radial_coordinate_map read: the core
#: profile and its grids, the time pairing, and the equilibrium as
#: as_equilibrium adapts it.
_GRADIENT_CORE_READS = (
    "core_profiles.time", "core_profiles.profiles_1d.{i}.time",
    "core_profiles.profiles_1d.{i}.grid.psi", "core_profiles.profiles_1d.{i}.grid.rho_pol_norm",
    "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
    # a stored rho_tor_norm grid is identified with the slice's own surfaces
    "equilibrium.time_slice.{i}.profiles_1d.rho_tor_norm",
)
_GRADIENT_LEAF_READS = {
    "electron_temperature_profile_gradient": ("core_profiles.profiles_1d.{i}.electrons.temperature",),
    "electron_density_profile_gradient": ("core_profiles.profiles_1d.{i}.electrons.density",),
    "ion_temperature_profile_gradient": ("core_profiles.profiles_1d.{i}.ion.{j}.temperature",),
}

#: The view defaults for these two apply only while no convention is chosen:
#: a convention resolves both itself (``"none"`` is the controls' no-convention).
_WITHOUT_CONVENTION = {"convention": ("none",)}

for _name in _GRADIENT_PROFILES:
    RECIPES[_name] = CallableRecipe(
        builder=(lambda plot_name: (
            lambda ods, **options: _build_profile_gradient(ods, _plot_name=plot_name, **options)
        ))(_name),
        description=(
            "Normalized logarithmic gradient -L d ln f/dx of a core profile through the "
            "equilibrium slice at its time, with the abscissa, gradient coordinate and "
            "reference length stated and recorded."
        ),
        available=_gradient_available(_name),
        reads=(*_GRADIENT_CORE_READS, *_GRADIENT_LEAF_READS[_name], *_PROFILE_FIT_EQUILIBRIUM_READS),
        backend=OMAS_BOUND,
        reason=(
            "vaft.process.profile_gradients.radial_coordinate_map selects the slice with "
            "ODS item access and adapts it through vaft.process.equilibrium.as_equilibrium"
        ),
        coordinates=CoordinateDeclaration(_GRADIENT_DEFAULTS["coordinate"], GRADIENT_COORDINATES),
        choices={
            "gradient_coordinate": ChoiceDeclaration(
                _GRADIENT_DEFAULTS["gradient_coordinate"], GRADIENT_COORDINATES, applies_to=_WITHOUT_CONVENTION),
            "reference_length": ChoiceDeclaration(
                _GRADIENT_DEFAULTS["reference_length"], GRADIENT_REFERENCE_LENGTHS, applies_to=_WITHOUT_CONVENTION),
            "convention": ChoiceDeclaration(None, GRADIENT_VIEW_CONVENTIONS),
        },
    )
del _name


#: What ``time=`` selects in each computed view that draws one instant
#: (``CallableRecipe.time_axis``); a view not named here draws none and
#: refuses ``time=``.  Declared in one table so the whole policy is readable
#: at once, and checked against behaviour by test_plot_time_option.py.
_CALLABLE_TIME_AXES: dict[str, str] = {
    **dict.fromkeys(
        (
            "equilibrium_geometry_topview", "machine_geometry_topview", "machine_geometry3d",
            "equilibrium_overview_constraints", "equilibrium_overview_residuals",
            "equilibrium_overview_fit_quality", "equilibrium_overview_verification",
            "equilibrium_overview_constraint_weights", "equilibrium_overview_pressure_weight_scan",
            "electron_temperature_field", "electron_density_field",
        ),
        "equilibrium.time_slice",
    ),
    **dict.fromkeys(
        (
            "mhd_linear_profile_displacement", "mhd_linear_profile_b_field_perturbed",
            "mhd_linear_profile_resonant_flux", "mhd_linear_profile_island_width",
            # the same (time_slice, n_tor) cell selection as the profiles above
            "mhd_linear_profile_chirikov", "mhd_linear_field_spectrum",
            "mhd_linear_spectrum_b_field_perturbed", "mhd_linear_geometry_island",
        ),
        "mhd_linear.time_slice",
    ),
    **dict.fromkeys(
        (
            "neoclassical_profile_bootstrap_current",
            "core_profiles_profile_zeff", "impurity_profile_composition",
            "impurity_profile_charge_state_fraction",
            "electron_temperature_profile_gradient", "electron_density_profile_gradient",
            "ion_temperature_profile_gradient",
        ),
        "core_profiles.profiles_1d",
    ),
    **dict.fromkeys(
        (
            "equilibrium_overview", "equilibrium_field_psi_vacuum", "vacuum_field",
            "pf_plasma_geometry_poloidal", "passive_structure_field_wall_reduction",
            "mirnov_spatial_phase",
            "camera_visible_image", "camera_visible_image_frame",
            "camera_visible_image_efit_overlay", "camera_visible_image_field_line",
            "camera_visible_image_fluctuation", "camera_visible_image_mhd_power",
            "nbi_profile_electron_heating", "nbi_profile_ion_heating",
            "nbi_profile_current_drive",
            "vacuum_field_midplane", "impa_profile_field",
            "camera_visible_image_vacuum_field_line",
            "thomson_scattering_profile_fit", "charge_exchange_profile_fit",
            # _coil_set_excitation resolves time= to the nearest current sample
            "coil_3d_profile_current", "coil_3d_spectrum_current",
        ),
        OWN_TIME,
    ),
}
for _name, _axis in _CALLABLE_TIME_AXES.items():
    RECIPES[_name] = dataclasses.replace(RECIPES[_name], time_axis=_axis)
del _name, _axis


# ---------------------------------------------------------------------------
# Two fluctuation channels compared: coherence and phase
# ---------------------------------------------------------------------------

#: The channels ``diagnostics_spectrum_coherence`` can compare:
#: ``diagnostic -> (container, signal templates, time templates, name template)``.
_COHERENCE_SOURCES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...], str]] = {
    # the same signal family, in the same order, as
    # vaft.omas.fluctuation.FLUCTUATION_DIAGNOSTICS: a product listed by
    # fluctuation_bandwidths() is selectable here
    "mirnov": (
        "magnetics.b_field_pol_probe",
        ("magnetics.b_field_pol_probe.{i}.voltage.data", "magnetics.b_field_pol_probe.{i}.field.data"),
        ("magnetics.b_field_pol_probe.{i}.voltage.time", "magnetics.b_field_pol_probe.{i}.field.time",
         "magnetics.time"),
        "magnetics.b_field_pol_probe.{i}.name",
    ),
    "soft_x_rays": (
        "soft_x_rays.channel",
        ("soft_x_rays.channel.{i}.brightness.data", "soft_x_rays.channel.{i}.power.data"),
        ("soft_x_rays.channel.{i}.brightness.time", "soft_x_rays.channel.{i}.power.time", "soft_x_rays.time"),
        "soft_x_rays.channel.{i}.name",
    ),
    "interferometer": (
        "interferometer.channel",
        ("interferometer.channel.{i}.n_e_line.data",),
        ("interferometer.channel.{i}.n_e_line.time", "interferometer.time"),
        "interferometer.channel.{i}.name",
    ),
}
_COHERENCE_ALIASES = {
    "magnetics": "mirnov", "b_field_pol_probe": "mirnov", "mirnov": "mirnov",
    "soft_x_rays": "soft_x_rays", "sxr": "soft_x_rays", "soft_x_ray": "soft_x_rays",
    "interferometer": "interferometer",
}


def _coherence_record(ods: Any, diagnostic: str, index: int) -> tuple[np.ndarray, np.ndarray] | None:
    """``(time, values)`` of one channel when it holds a signal on a matching time base."""
    container, signals, times, _ = _COHERENCE_SOURCES[diagnostic]
    values = _first_array(ods, signals, i=index)
    if values is None or values.size < 2:
        return None
    values = np.asarray(values, dtype=float).reshape(-1)
    time = _first_time(ods, times, i=index)
    if time is None or np.asarray(time).size != values.size:
        return None
    return np.asarray(time, dtype=float).reshape(-1), values


def _coherence_channels(ods: Any) -> list[tuple[str, int]]:
    """Every ``(diagnostic, index)`` that carries a signal, Mirnov first."""
    found = []
    for diagnostic, (container, *_rest) in _COHERENCE_SOURCES.items():
        for index in range(_count(ods, container)):
            if _coherence_record(ods, diagnostic, index) is not None:
                found.append((diagnostic, index))
    return found


def _coherence_available(ods: Any) -> str | None:
    if len(_coherence_channels(ods)) < 2:
        return "two fluctuation channels (Mirnov, soft X-ray or interferometer) carrying a signal"
    return None


def _resolve_coherence_signal(ods: Any, spec: Any) -> tuple[str, int]:
    """``(diagnostic, index)`` named by a channel spec.

    A spec is an index (a Mirnov probe), ``"diagnostic:index"`` or
    ``"diagnostic:name"`` (``"sxr:3"``, ``"mirnov:OutMirnov_45_L1-01"``), a
    ``(diagnostic, index_or_name)`` pair, an IDS path to the channel
    (``"soft_x_rays.channel.2"``), or a channel name alone.
    """
    if isinstance(spec, (int, np.integer)):
        return "mirnov", int(spec)
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        diagnostic, reference = spec
    elif isinstance(spec, str) and ":" in spec:
        diagnostic, reference = spec.split(":", 1)
    elif isinstance(spec, str):
        for diagnostic, (container, *_rest) in _COHERENCE_SOURCES.items():
            if spec.startswith(container + "."):
                tail = spec[len(container) + 1:].split(".", 1)[0]
                if tail.isdigit():
                    return diagnostic, int(tail)
        for diagnostic, (container, _s, _t, name_path) in _COHERENCE_SOURCES.items():
            for index in range(_count(ods, container)):
                if _get(ods, name_path.format(i=index)) == spec:
                    return diagnostic, index
        raise ValueError(f"no fluctuation channel is named {spec!r}")
    else:
        raise ValueError(
            "a channel is an index, 'diagnostic:index', 'diagnostic:name', an IDS path "
            f"or a channel name; got {spec!r}"
        )
    key = _COHERENCE_ALIASES.get(str(diagnostic).strip().lower())
    if key is None:
        raise ValueError(
            f"unknown diagnostic {diagnostic!r}; choose one of {', '.join(sorted(_COHERENCE_ALIASES))}"
        )
    reference = reference.strip() if isinstance(reference, str) else reference
    if isinstance(reference, (int, np.integer)) or (isinstance(reference, str) and reference.isdigit()):
        return key, int(reference)
    container, _s, _t, name_path = _COHERENCE_SOURCES[key]
    for index in range(_count(ods, container)):
        if _get(ods, name_path.format(i=index)) == reference:
            return key, index
    raise ValueError(f"no {key} channel is named {reference!r}")


def _build_diagnostics_spectrum_coherence(
    ods: Any,
    *,
    x_signal: Any = None,
    y_signal: Any = None,
    time_range: Any = None,
    nperseg: int | None = None,
    noverlap: int | None = None,
    window: str = "hann",
    detrend: Any = "constant",
    sample_rate: float | None = None,
    frequency_range: Any = None,
    max_frequency: float | None = None,
    **_: Any,
) -> Panels:
    """Coherence and phase of ``y_signal`` relative to ``x_signal``.

    With neither named, the first two channels that carry a signal are compared
    (Mirnov first).  The two records meet on one grid over their overlap by
    :func:`vaft.process.fluctuation.cross_spectrum`, which records the grid;
    ``time_range`` restricts both first.  ``frequency_range``/``max_frequency``
    crop what is drawn, never what is computed.
    """
    from dataclasses import replace as _replace

    from vaft.plot.fluctuation import cross_spectrum_model
    from vaft.process.fluctuation import cross_spectrum

    channels = _coherence_channels(ods)
    picked = []
    for spec, fallback in ((x_signal, 0), (y_signal, 1)):
        if spec is not None:
            picked.append(_resolve_coherence_signal(ods, spec))
        else:
            remaining = [c for c in channels if c not in picked]
            if not remaining:
                raise ValueError(f"a coherence needs {_coherence_available(ods) or 'two channels'}")
            picked.append(remaining[0])
    records = []
    labels = []
    for diagnostic, index in picked:
        record = _coherence_record(ods, diagnostic, index)
        if record is None:
            raise ValueError(f"{diagnostic} channel {index} carries no signal on a matching time base")
        time, values = record
        if time_range is not None:
            keep = (time >= float(time_range[0])) & (time <= float(time_range[1]))
            time, values = time[keep], values[keep]
        records.append((time, values))
        name_path = _COHERENCE_SOURCES[diagnostic][3]
        labels.append(_channel_label(ods, name_path, index, f"{diagnostic} {index}"))
    (time_x, x), (time_y, y) = records
    result = cross_spectrum(
        time_x, x, time_y, y, sample_rate=sample_rate, nperseg=nperseg, noverlap=noverlap,
        window=window, detrend=detrend,
    )
    band = f"0-{float(result.frequency[-1]):g} Hz" if result.frequency.size else "no frequency bin"
    if frequency_range is not None:
        keep = (result.frequency >= float(frequency_range[0])) & (result.frequency <= float(frequency_range[1]))
        if not keep.any():
            raise ValueError(
                f"frequency_range=({float(frequency_range[0]):g}, {float(frequency_range[1]):g}) Hz "
                "leaves no frequency "
                f"bin of the cross-spectrum, which spans {band}"
            )
        result = _replace(
            result, frequency=result.frequency[keep], csd=result.csd[keep],
            coherence=result.coherence[keep], phase=result.phase[keep],
        )
    if max_frequency is not None and not (result.frequency <= float(max_frequency)).any():
        raise ValueError(
            f"max_frequency={float(max_frequency):g} Hz leaves no frequency bin of the "
            f"cross-spectrum, which spans {band}"
        )
    grid = (
        f"{result.sample_rate / 1e3:.4g} kHz grid, {result.time_range[0]:.4g}-{result.time_range[1]:.4g} s"
        + (f", resampled {'/'.join(result.resampled)}" if result.resampled else "")
    )
    return cross_spectrum_model(
        result, x_label=labels[0], y_label=labels[1], max_frequency=max_frequency,
        title=f"y = {labels[1]} relative to x = {labels[0]}\n({grid})",
    )


RECIPES["diagnostics_spectrum_coherence"] = CallableRecipe(
    builder=_build_diagnostics_spectrum_coherence,
    description="Coherence with its 95 % line and relative phase of two fluctuation channels.",
    available=_coherence_available,
    reads=tuple(
        template
        for _container, signals, times, name in _COHERENCE_SOURCES.values()
        for template in (*signals, *times, name)
    ),
    backend=NEUTRAL,
    windowed=True,
)


def build_model(name: str, entries: Sequence[tuple[str, Any]], **options: Any) -> Any:
    """Build the view model for canonical plot ``name`` from ``entries``.

    ``entries`` is the ``(label, ods)`` sequence produced by
    :func:`normalize_entries`.  Line, profile and geometry families draw every
    entry; the single-ODS families (2D fields, spectrograms, power spectra)
    use the first entry and ignore the rest.
    """
    try:
        recipe = RECIPES[name]
    except KeyError:
        raise KeyError(
            f"no extraction recipe for {name!r}; "
            "use available_plots() to list the supported plots"
        ) from None
    if not entries:
        raise ValueError("no entries were supplied")

    requested = [option for option in EMISSION_OPTIONS if options.get(option) is not None]
    if requested and not _reads_processed_line(recipe):
        raise ValueError(
            f"{', '.join(requested)} selects a spectral line and {name!r} does "
            "not read one; it is accepted by plots whose path names "
            "processed_line"
        )

    if options.get("time") is not None:
        options = _resolve_time_option(name, entries, options)

    if isinstance(recipe, LineRecipe):
        return _build_line_series(entries, recipe, _plot_name=name, **options)
    if isinstance(recipe, ProfileRecipe):
        return _build_profile_1d(entries, recipe, _plot_name=name, **options)
    if isinstance(recipe, ChannelProfileRecipe):
        return _build_channel_profile(entries, recipe, _plot_name=name, **options)
    if isinstance(recipe, PanelRecipe):
        return _build_panels(entries, recipe, **options)
    if isinstance(recipe, GeometryRecipe):
        return _build_geometry_entries(entries, recipe, **options)
    if isinstance(recipe, FieldRecipe):
        return _build_field_2d(entries[0][1], recipe, **options)
    if isinstance(recipe, SpectrogramRecipe):
        return _build_spectrogram(entries[0][1], recipe, **options)
    if isinstance(recipe, PowerSpectrumRecipe):
        return _build_power_spectrum(entries[0][1], recipe, **options)
    if isinstance(recipe, CallableRecipe):
        if recipe.multi_entry:
            return recipe.builder(
                [(label, _ods_for_callable(obj, name)) for label, obj in entries], **options
            )
        return recipe.builder(_ods_for_callable(entries[0][1], name), **options)
    raise TypeError(f"unsupported recipe type {type(recipe).__name__} for {name!r}")


def _ods_for_callable(obj: Any, name: str) -> Any:
    """The object a code-backed builder receives.

    A neutral builder (``CallableRecipe.backend == NEUTRAL``) reads through
    the accessor and takes the object as it is.  An OMAS-bound builder calls
    functions written for an OMAS ODS: an entry of another data model that can
    convert itself (``as_ods_for``, as ``vaft.imas.IDSEntry`` does) is asked
    for an ODS holding only the IDS the plot declares, plus the data entry
    that names the shot.  An input that cannot supply that -- a lazily loaded
    IMAS handle, or a lazy OMAS store whose unfetched leaves a deep copy would
    miss -- is read through the accessor instead: exactly the paths the recipe
    declares in ``reads`` are materialised into a private ODS
    (:func:`materialise_reads`).  A plain ODS is handed over as it is.
    Path-driven recipes never come this way.
    """
    recipe = RECIPES[name]
    if recipe.backend == NEUTRAL:
        return obj
    if converts_for_builder(obj, name):
        return obj.as_ods_for(required_ids(name) + ("dataset_description",))
    if materialises_for_builder(obj, name):
        return materialise_reads(obj, name)
    return obj


def _can_convert(obj: Any, name: str) -> bool:
    """Whether ``obj`` converts itself whole for plot ``name`` (an eager IMAS entry)."""
    if not hasattr(obj, "as_ods_for"):
        return False
    can = getattr(obj, "can_convert", None)
    return True if can is None else bool(can(required_ids(name)))


def is_lazy_ods(obj: Any) -> bool:
    """Whether ``obj`` is a lazy OMAS store (``vaft.database.lazy_ods.HSDSODS``).

    Matched by name so this module never imports the database package: such
    an ODS fetches a leaf on first read, so a deep copy of an unfetched root
    is empty and a builder that copies has to be handed its reads instead.
    """
    return type(obj).__name__ == "HSDSODS" and getattr(obj, "store", None) is not None


_TEMPLATE_INDEX = re.compile(r"\.(\{[a-z]\}|:)(?=\.|$)")


def expand_template(obj: Any, template: str) -> list[str]:
    """The concrete paths ``template`` names in ``obj``, one per enumerated index.

    ``pf_active.coil.{i}.current.data`` becomes one path per coil the object
    holds (``_count`` of the container), nested placeholders left to right; a
    container the object lacks contributes nothing.
    """
    match = _TEMPLATE_INDEX.search(template)
    if match is None:
        return [template]
    head, tail = template[: match.start()], template[match.end():]
    paths: list[str] = []
    for index in range(_count(obj, head)):
        paths.extend(expand_template(obj, f"{head}.{index}{tail}"))
    return paths


def materialise_reads(obj: Any, name: str) -> Any:
    """A private ODS holding what OMAS-bound plot ``name`` declares in ``reads``.

    Every leaf template is expanded over the object's own indices and read
    through the accessor, so a lazy remote store fetches exactly the leaves
    the builder will touch and a native IMAS entry is read without conversion.
    A bare IDS root in ``reads`` (the builder deep-copies the whole IDS) is
    copied whole: from the entry's own conversion of that one IDS, from a
    lazy OMAS store by walking its index, or from a plain ODS.  A lazily
    loaded IMAS handle cannot supply a whole IDS and is refused by name.
    """
    from omas import ODS

    recipe = RECIPES[name]
    private = ODS(consistency_check=False)
    templates = (*recipe.reads, "dataset_description.data_entry.pulse")
    # Roots first: a whole IDS the input cannot supply is refused before any
    # leaf is read.
    for template in [t for t in templates if "." not in t] + [t for t in templates if "." in t]:
        if "." not in template:
            _copy_root(obj, template, private, name)
        else:
            _materialise_template(obj, template, private)
    _decode_code_parameters(private)
    return private


def _decode_code_parameters(private: Any) -> None:
    """Turn the ``code.parameters`` XML text a data model stores into the tree helpers read.

    Conversion and eager loading decode it on the way in; the accessor hands
    the stored text back, and a helper reading ``code.parameters.cocos``
    through it would see nothing.
    """
    from omas.omas_core import CodeParameters

    for path in list(private.flat()):
        if not path.endswith(".code.parameters") or not isinstance(private[path], str):
            continue
        text = private[path]
        if not text.lstrip().startswith("<"):
            continue  # not XML: a JSON stage blob stays what it is
        decoded = CodeParameters()
        decoded.from_string(text)
        private[path] = decoded


def _materialise_template(obj: Any, template: str, private: Any) -> None:
    """Read one template's leaves into ``private``, keeping the arrays of structures whole.

    Every element of an enumerated container is created in ``private`` even
    when it holds none of this template's leaves, so a helper that indexes
    the array (``ods["magnetics.b_field_pol_probe"][k]``) finds the same
    elements, at the same indices, as in the input.
    """
    from omas import ODS

    match = _TEMPLATE_INDEX.search(template)
    if match is None:
        value = _get(obj, template)
        if value is not None:
            private[template] = value
        return
    head, tail = template[: match.start()], template[match.end():]
    for index in range(_count(obj, head)):
        element = f"{head}.{index}"
        if not _has(private, element):
            private[element] = ODS(consistency_check=False)
        _materialise_template(obj, f"{element}{tail}", private)


def _copy_root(obj: Any, root: str, private: Any, name: str) -> None:
    import copy

    convert = getattr(obj, "as_ods_for", None)
    if convert is not None:
        can = getattr(obj, "can_convert", None)
        if can is not None and not can((root,)):
            raise NotImplementedError(
                f"plot {name!r} deep-copies the whole {root!r} IDS, which this lazily loaded "
                f"IMAS handle cannot supply; load the shot eagerly (lazy=False) for it"
            )
        source = convert((root,))
        if _has(source, root):
            private[root] = copy.deepcopy(source[root])
        return
    store = getattr(obj, "store", None)
    if is_lazy_ods(obj) and root in {str(key) for key in store.keys("")}:
        # Walk the store's index: a leaf is what the store can fetch, the
        # rest are structures and arrays of structures to descend.  Each leaf
        # is read through the ODS, so a value the caller wrote over the store
        # is what travels.
        def walk(location: str) -> None:
            for child in store.keys(location):
                below = f"{location}.{child}"
                if store.__contains__(below):
                    private[below] = _get(obj, below)
                else:
                    walk(below)

        walk(root)
        return
    if _has(obj, root):
        private[root] = copy.deepcopy(obj[root])


def converts_for_builder(obj: Any, name: str) -> bool:
    """Whether plot ``name`` would convert ``obj`` whole before building (for discovery)."""
    recipe = RECIPES.get(name)
    return (
        isinstance(recipe, CallableRecipe)
        and recipe.backend == OMAS_BOUND
        and _can_convert(obj, name)
    )


def materialises_for_builder(obj: Any, name: str) -> bool:
    """Whether plot ``name`` would read ``obj``'s declared paths into a private ODS.

    A lazy OMAS store, or an IMAS entry that cannot convert itself whole (a
    lazily loaded remote handle).
    """
    recipe = RECIPES.get(name)
    if not isinstance(recipe, CallableRecipe) or recipe.backend != OMAS_BOUND:
        return False
    return is_lazy_ods(obj) or (hasattr(obj, "as_ods_for") and not _can_convert(obj, name))


def conversion_reason(name: str) -> str:
    """Why plot ``name`` converts a non-OMAS input, or ``""`` when it never does."""
    recipe = RECIPES.get(name)
    return recipe.reason if isinstance(recipe, CallableRecipe) else ""


# ---------------------------------------------------------------------------
# Edge-q estimates for shots without an equilibrium
# ---------------------------------------------------------------------------

#: ``summary_time_<quantity>`` -> (EdgeQEstimate field, y label, unit). The
#: estimate's label comes from the result ("q95 (START estimate)"), never bare q95.
EDGE_Q_VIEWS: dict[str, tuple[str, str, str]] = {
    "summary_time_estimated_q95": ("estimated_q95", "", ""),
    "summary_time_q_star_cylindrical": ("q_star_cylindrical", "q* (Menard, cylindrical)", ""),
    "summary_time_q_star_kink": ("q_star_kink", "q* (Freidberg kink)", ""),
    "summary_time_normalized_current": ("normalized_current", "I_N = I_p/(a B_T)", "MA/(m T)"),
}

#: The ``estimate_from=``, ``scaling=`` and ``configuration=`` vocabularies.
EDGE_Q_SOURCES = ("auto", "equilibrium", "magnetics")
Q95_SCALINGS = ("start", "iter")
START_CONFIGURATIONS = ("limiter", "double_null")

#: What :func:`vaft.omas.edge_q.edge_q_estimate` reads, for either source.
_EDGE_Q_READS = (
    "equilibrium.time", "equilibrium.vacuum_toroidal_field.r0", "equilibrium.vacuum_toroidal_field.b0",
    "equilibrium.time_slice.{i}.boundary.minor_radius", "equilibrium.time_slice.{i}.boundary.geometric_axis.r",
    "equilibrium.time_slice.{i}.boundary.elongation", "equilibrium.time_slice.{i}.boundary.triangularity",
    "equilibrium.time_slice.{i}.boundary.outline.r", "equilibrium.time_slice.{i}.boundary.outline.z",
    "equilibrium.time_slice.{i}.global_quantities.ip", "equilibrium.time_slice.{i}.global_quantities.q_95",
    "magnetics.ip.0.data", "magnetics.ip.0.time", "magnetics.time",
    "tf.time", "tf.b_field_tor_vacuum_r.data",
    "dataset_description.data_entry.pulse",
)


def _edge_q_available(ods: Any) -> str | None:
    """Why ``ods`` has neither an equilibrium nor a magnetics current to estimate from.

    The same predicates :func:`vaft.omas.edge_q.edge_q_estimate` chooses its
    source by, so discovery never advertises an input the builder then refuses.
    """
    from vaft.omas.edge_q import _equilibrium_usable, _magnetics_usable

    if _equilibrium_usable(ods) or _magnetics_usable(ods):
        return None
    return ("needs equilibrium slices with a boundary, equilibrium.time and the vacuum field, "
            "or magnetics.ip with the tf field")


def _build_edge_q_time(entries: Sequence[tuple[str, Any]], *, _plot_name: str, **options: Any) -> LineSeries:
    """One edge-q proxy against time, every entry overlaid, provenance in the legend.

    ``estimate_from=``, ``estimate_shape=``, ``q95_scaling=`` and
    ``start_configuration=`` are :func:`vaft.omas.edge_q.edge_q_estimate`'s
    ``source``, ``shape``, ``scaling`` and ``configuration``; the scaling and the
    stand-in shape default to the machine description. ``estimate_from="auto"``
    (the default) draws the full-shot magnetics trace when the ODS has one, else
    the equilibrium slices. On the estimated-q95 view each entry's equilibrium
    q95 is overlaid as markers where the ODS has one.
    """
    from vaft.omas.edge_q import edge_q_estimate

    key, quantity_label, unit = EDGE_Q_VIEWS[_plot_name]
    window = _range_option(options, "time_range")
    from vaft.omas.edge_q import _magnetics_usable

    kwargs = {argument: options[option] for option, argument in (
        ("estimate_shape", "shape"), ("q95_scaling", "scaling"), ("start_configuration", "configuration"))
        if options.get(option) is not None}
    source = options.get("estimate_from") or "auto"
    several = len(entries) > 1
    series: list[Series] = []
    estimates: list[Series] = []
    titles: set[str] = set()
    for position, (label, ods) in enumerate(entries):
        # The plot's "auto" is the full-shot magnetics trace when there is one:
        # the equilibrium slices then overlay it as the check.
        resolved = ("magnetics" if _magnetics_usable(ods) else "equilibrium") if source == "auto" else source
        try:
            result = edge_q_estimate(ods, source=resolved, **kwargs)
        except ValueError as error:
            if "configuration" in kwargs and str(error).startswith("configuration "):
                # The formula names its own argument; the view's option is start_configuration.
                raise ValueError(
                    f"start_configuration={kwargs['configuration']!r} applies to q95_scaling='start' only; "
                    f"the {str(kwargs.get('scaling', 'start')).upper()} guideline has no configuration factor"
                ) from error
            raise
        name = result.label if key == "estimated_q95" else quantity_label
        titles.add(name)
        time = np.asarray(result.time, dtype=float)
        keep = np.ones(time.shape, dtype=bool) if window is None else (time >= window[0]) & (time <= window[1])
        shape_note = "" if result.source == "equilibrium" and result.shape_source.startswith("equilibrium") else (
            "default shape" if result.shape_source.startswith("the default shape") else "caller shape")
        parts = ([str(label)] if several else []) + ([name] if key == "estimated_q95" else [])
        parts.append(f"from {result.source}" + (f", {shape_note}" if shape_note else ""))
        style = {"color": palette(position)} if several else {}
        series.append(Series(x=time[keep], y=np.asarray(getattr(result, key), dtype=float)[keep],
                             label=", ".join(parts), entry=str(label), style=style))
        estimates.append(series[-1])
        if key == "estimated_q95" and result.equilibrium_q95 is not None:
            eq_time = np.asarray(result.equilibrium_time, dtype=float)
            eq_keep = np.ones(eq_time.shape, dtype=bool) if window is None else (
                (eq_time >= window[0]) & (eq_time <= window[1]))
            eq_label = f"{label} q95 (equilibrium)" if several else "q95 (equilibrium)"
            series.append(Series(x=eq_time[eq_keep], y=result.equilibrium_q95[eq_keep], label=eq_label,
                                 entry=str(label),
                                 style={"marker": "o", "linestyle": "none", **style}))
    heading = titles.pop() if len(titles) == 1 else "q95 (estimate)"
    y_label = heading
    shot = _entry_shot(entries)
    title = options.get("title") or (f"{heading} #{shot}" if shot else heading)
    return LineSeries(
        series=tuple(series),
        x_label="Time", x_unit="s",
        y_label=y_label, y_unit=unit,
        title=title,
        x_limits=window if window is not None else _finite_span([s.x[np.isfinite(s.y)] for s in estimates]),
    )


for _name in EDGE_Q_VIEWS:
    RECIPES[_name] = CallableRecipe(
        builder=(lambda plot_name: (
            lambda entries, **options: _build_edge_q_time(entries, _plot_name=plot_name, **options)
        ))(_name),
        description=(
            "An edge-q proxy from global shape, plasma current and toroidal field against time "
            "(vaft.omas.edge_q.edge_q_estimate), with the scaling and the shape's source stated."
        ),
        available=_edge_q_available,
        reads=_EDGE_Q_READS,
        backend=NEUTRAL,
        multi_entry=True,
        windowed=True,
        choices={
            "estimate_from": ChoiceDeclaration("auto", EDGE_Q_SOURCES),
            "q95_scaling": ChoiceDeclaration(None, Q95_SCALINGS),
            "start_configuration": ChoiceDeclaration(None, START_CONFIGURATIONS),
        },
    )

# ---------------------------------------------------------------------------
# Separatrix balance: signed dRsep against time (#2325)
# ---------------------------------------------------------------------------

#: The plots that read the separatrix-balance history, and the options only
#: they declare: ``dn_tolerance`` (metres, an explicitly requested DN band)
#: and ``native_overlay`` (the source code's own value beside the derived one).
SEPARATRIX_BALANCE_PLOTS = frozenset({"equilibrium_time_d_r_sep"})
SEPARATRIX_BALANCE_OPTIONS = frozenset({"dn_tolerance", "native_overlay"})

#: Legend names of the traces, kept apart so a confirmed limited slice can
#: never be read as a balanced double null at zero.
D_R_SEP_CHANNEL = "dRsep"
D_R_SEP_LIMITED_CHANNEL = "limited (no dRsep)"
D_R_SEP_NATIVE_CHANNEL = "EFIT DRSEP (native)"

#: What :func:`vaft.process.equilibrium.separatrix_balance_series` reads: one
#: boundary analysis per slice (:func:`as_equilibrium`) and the a-file scalars.
_D_R_SEP_READS = (
    "equilibrium.time", "equilibrium.time_slice.{i}.time",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim1",
    "equilibrium.time_slice.{i}.profiles_2d.0.grid.dim2",
    "equilibrium.time_slice.{i}.profiles_2d.0.psi",
    "equilibrium.time_slice.{i}.global_quantities.psi_axis",
    "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
    "equilibrium.time_slice.{i}.global_quantities.ip",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z",
    "equilibrium.time_slice.{i}.boundary.outline.r",
    "equilibrium.time_slice.{i}.boundary.outline.z",
    # as_equilibrium carries the flux functions along with the map.
    "equilibrium.time_slice.{i}.profiles_1d.psi", "equilibrium.time_slice.{i}.profiles_1d.q",
    "equilibrium.time_slice.{i}.profiles_1d.f", "equilibrium.time_slice.{i}.profiles_1d.pressure",
    "equilibrium.time_slice.{i}.profiles_1d.dpressure_dpsi",
    "equilibrium.time_slice.{i}.profiles_1d.f_df_dpsi",
    "equilibrium.ids_properties.cocos",
    "equilibrium.vacuum_toroidal_field.r0", "equilibrium.vacuum_toroidal_field.b0",
    "wall.description_2d.0.limiter.unit.0.outline.r",
    "wall.description_2d.0.limiter.unit.0.outline.z",
    "equilibrium.code.parameters",
    "dataset_description.data_entry.pulse",
)


def _d_r_sep_available(ods: Any) -> str | None:
    """Why ``ods`` holds no equilibrium slice with a psi map to analyse."""
    if not _count(ods, "equilibrium.time_slice"):
        return "needs equilibrium.time_slice entries"
    for index in range(_count(ods, "equilibrium.time_slice")):
        if _array(ods, f"equilibrium.time_slice.{index}.profiles_2d.0.psi") is not None:
            return None
    return "needs an equilibrium slice with profiles_2d.0.psi"


#: ``dn_tolerance=`` value that draws each slice's declared eps_DN
#: (:attr:`SeparatrixBalanceSeries.double_null_tolerance`) instead of one width.
DN_TOLERANCE_DECLARED = "declared"


def _dn_tolerance_option(options: Mapping[str, Any]) -> float | str | None:
    """The requested DN band: a half-width in metres, ``"declared"``, or ``None``."""
    value = options.get("dn_tolerance")
    if value is None:
        return None
    if isinstance(value, str):
        if value != DN_TOLERANCE_DECLARED:
            raise ValueError(
                f"dn_tolerance must be a distance in metres or {DN_TOLERANCE_DECLARED!r}; got {value!r}")
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"dn_tolerance must be a distance in metres; got {value!r}")
    tolerance = float(value)
    if not (np.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError(f"dn_tolerance must be a positive distance in metres; got {value!r}")
    return tolerance


#: Half-width [s] given to the reference lines when every drawn slice sits at
#: one time, so the zero line still has a length to be drawn over.
_D_R_SEP_POINT_SPAN_S = 1e-3


def _d_r_sep_slices(record: Any, window: tuple[float, float] | None) -> tuple[np.ndarray, ...]:
    """``(time, state, d_r_sep, native, eps_DN)`` of one record, in drawing order.

    Slices stay in stored order when their finite times already increase, so
    a slice without a time remains in the trace as a NaN sample and still
    breaks the line where it sits.  An unordered history is sorted by time,
    and a slice without a time then has no place: it is dropped with a
    warning.  Only a valid slice keeps a number.
    """
    time = np.asarray(record.time, dtype=float)
    state = np.asarray(record.state, dtype=object)
    finite = np.isfinite(time)
    inside = np.ones(time.shape, dtype=bool) if window is None else (
        ~finite | ((time >= window[0]) & (time <= window[1])))
    if np.all(np.diff(time[finite]) >= 0.0):
        order = np.flatnonzero(inside)
    else:
        if (~finite).any():
            warnings.warn(
                f"equilibrium_time_d_r_sep: {int((~finite).sum())} slice(s) without a time are dropped "
                "from an unordered history", stacklevel=3)
        kept = np.flatnonzero(inside & finite)
        order = kept[np.argsort(time[kept], kind="stable")]
    state = state[order]
    # The record already holds NaN for every state but valid; the plot does
    # not rely on that staying so.
    values = np.where(state == "valid", np.asarray(record.d_r_sep, dtype=float)[order], np.nan)
    return (time[order], state, values, np.asarray(record.native_d_r_sep, dtype=float)[order],
            np.asarray(record.double_null_tolerance, dtype=float)[order])


def _build_d_r_sep_time(entries: Sequence[tuple[str, Any]], **options: Any) -> LineSeries:
    """Signed dRsep against time, every entry overlaid on its own time base.

    Every number comes from :func:`vaft.process.equilibrium.separatrix_balance_series`;
    nothing here locates a saddle or inverts a flux map (#2270), and the input
    is never written.  A valid slice is drawn as its signed value; a confirmed
    limited slice is an ``x`` at zero under its own legend entry -- a category
    on the axis, not a sample, and absent from the dRsep trace itself; every
    other state is a NaN in the trace, so no line joins across it.  The zero
    line is drawn whenever there is a time to draw it over.
    ``native_overlay=True`` adds the aligned EFIT ``DRSEP``; ``dn_tolerance=``
    draws the band's limits about zero only when asked for: one half-width in
    metres, or ``"declared"`` for each slice's own eps_DN = 0.005 a (the
    width the topology classification uses).
    """
    from vaft.process.equilibrium import separatrix_balance_series

    if options.get("smooth") is not None:
        raise ValueError("equilibrium_time_d_r_sep takes no smooth=: a rolling window would bridge its gaps")
    window = _range_option(options, "time_range")
    tolerance = _dn_tolerance_option(options)
    native = options.get("native_overlay", False)
    if not isinstance(native, (bool, np.bool_)):
        raise ValueError(f"native_overlay must be True or False; got {native!r}")
    records = [(str(label), *_d_r_sep_slices(separatrix_balance_series(ods), window)) for label, ods in entries]
    x_display = _resolve_axis_display(
        "s", unit=options.get("xunit"), subject="equilibrium",
        series_values=[time[np.isfinite(time)] for _, time, *_ in records],
    )
    y_display = _resolve_axis_display(
        "m", unit=options.get("yunit"), subject="equilibrium",
        series_values=[values[np.isfinite(values)] for _, _, _, values, *_ in records],
    )
    xs, ys = x_display.scale, y_display.scale
    series: list[Series] = []
    for position, (label, time, state, values, native_values, declared) in enumerate(records):
        color = palette(position)
        if np.isfinite(values).any():
            series.append(Series(
                x=time * xs, y=values * ys, entry=label, channel=D_R_SEP_CHANNEL,
                # A marker on every sample: a valid slice between two gaps has
                # no neighbour to draw a line to and would otherwise vanish.
                style={"color": color, "marker": ".", "linewidth": 1.4},
            ))
        limited = state == "limited"
        if limited.any():
            series.append(Series(
                x=time[limited] * xs, y=np.zeros(int(limited.sum())), entry=label,
                channel=D_R_SEP_LIMITED_CHANNEL,
                style={"color": color, "marker": "x", "linestyle": "none", "markersize": 7,
                       "markeredgewidth": 1.5},
            ))
        if native and np.isfinite(native_values).any():
            series.append(Series(
                x=time * xs, y=native_values * ys, entry=label, channel=D_R_SEP_NATIVE_CHANNEL,
                style={"color": color, "linestyle": "--", "marker": "+", "linewidth": 1.0, "alpha": 0.8},
            ))
        if tolerance == DN_TOLERANCE_DECLARED and np.isfinite(declared).any():
            # eps_DN = 0.005 a changes with the minor radius, so the declared
            # band follows its slices and has a gap where none was declared.
            half = declared * ys
            series.append(Series(
                x=np.r_[time, np.nan, time] * xs, y=np.r_[half, np.nan, -half],
                entry=label, channel="DN tolerance ±eps_DN (declared)",
                # A tick at every slice keeps a lone declared value visible.
                style={"color": color, "linestyle": ":", "linewidth": 1.0, "marker": "_", "markersize": 8},
            ))
    if window is not None:
        span = (window[0], window[1])
    else:
        finite = np.concatenate([time[np.isfinite(time)] for _, time, *_ in records])
        span = None if finite.size == 0 else (float(finite.min()), float(finite.max()))
        if span is not None and span[1] == span[0]:
            span = (span[0] - _D_R_SEP_POINT_SPAN_S, span[1] + _D_R_SEP_POINT_SPAN_S)
    references: list[Series] = []
    if span is not None:
        span = (span[0] * xs, span[1] * xs)
        if tolerance is not None and tolerance != DN_TOLERANCE_DECLARED:
            # The limits of the band as lines, not a fill: a fill drawn
            # through the uncertainty machinery would follow uncertainty=.
            half = tolerance * ys
            references.append(Series(
                x=np.array([span[0], span[1], np.nan, span[0], span[1]]),
                y=np.array([half, half, np.nan, -half, -half]),
                label=f"DN tolerance ±{half:g} {y_display.unit}",
                style={"color": "emphasis:medium", "linestyle": ":", "linewidth": 1.0},
            ))
        # The zero of the signed axis: balanced double null.
        references.append(Series(x=np.array(span), y=np.zeros(2),
                                 style={"color": "emphasis:strong", "linewidth": 0.8}))
    heading = "Separatrix balance dRsep"
    return LineSeries(
        series=tuple(references + series),
        x_label="Time", x_unit=x_display.unit,
        y_label="dRsep = R_L - R_U", y_unit=y_display.unit,
        title=options.get("title") or _decorated_title(heading, y_display.unit, entries),
        x_limits=options.get("x_limits") or span,
        display=y_display,
    )


RECIPES["equilibrium_time_d_r_sep"] = CallableRecipe(
    builder=_build_d_r_sep_time,
    description=(
        "Signed outboard-midplane separatrix separation dRsep = R_L - R_U against time "
        "(vaft.process.equilibrium.separatrix_balance_series): limited slices as categorical "
        "markers, every other non-diverted slice a gap."
    ),
    available=_d_r_sep_available,
    reads=_D_R_SEP_READS,
    backend=OMAS_BOUND,
    reason="vaft.process.equilibrium.separatrix_balance_series subscripts the equilibrium IDS",
    multi_entry=True,
    windowed=True,
)

# The non-graphical views (tables and text summaries) keep their builders in
# their own module and register into RECIPES here, once every helper they share is defined.
from . import tables as _tables  # noqa: E402,F401
