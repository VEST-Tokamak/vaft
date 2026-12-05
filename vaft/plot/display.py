"""VAFT scientific display policy.

IMAS owns canonical storage units; this module owns how those values are
*displayed*: which unit conversions exist per physical quantity, which display
unit a subject prefers, how scaled axes (``n_e [10^18 m^-3]``) and scientific
notation are chosen, and the canonical title / channel-label grammar.

Three separate concepts (a unit fixes its scale; notation is chosen independently):

``unit``
    the axis bracket text, e.g. ``kA`` or ``10^18 m^-3``;
``scale``
    the multiplier from IMAS canonical values to displayed values;
``notation``
    how tick values are written (``auto`` / ``plain`` / ``scientific`` /
    ``scaled_axis`` / ``percent``).

The contract enforced here: changing the display unit always changes the
numeric scaling and the label together, and an unsupported unit raises instead
of silently falling back to factor 1.

The policy this module implements is documented in
``notebooks/plotting_sample_using_vaft_plot_module.ipynb``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType
import re
from typing import Any, Mapping

import numpy as np

# One definition of the torr, shared with the physics layer rather than rounded
# again here; `vaft.formula.constants` imports nothing, so this costs ~0.2 ms.
from vaft.formula.constants import PA_PER_TORR

__all__ = [
    "PSI_STYLES",
    "DisplaySpec",
    "QUANTITIES",
    "QuantityDisplay",
    "SUBJECT_UNIT_DEFAULTS",
    "SUBJECT_NOTATION_DEFAULTS",
    "RADIAL_COORDINATE_LABELS",
    "channel_label",
    "figure_title",
    "gradient_label",
    "quantity_for_unit",
    "resolve_display",
    "subject_display_name",
    "unit_markup",
]

#: How a poloidal-flux map is drawn (``style=`` of ``plot_equilibrium_field_psi``
#: and the slice overview).
#:
#: ``surfaces`` (default) -- line contours at fixed steps of normalised flux
#: from the magnetic axis to the boundary, so the axis, the nested internal
#: surfaces and the last closed surface are each identifiable; the flux
#: outside the plasma continues at the same spacing as thin grey lines.
#: ``normalized`` -- the same reading as a filled map of psi_N in [0, 1].
#: ``filled`` -- the raw psi field filled over its full range, the map that
#: shows the coils' flux; inside the plasma it is a single colour.
PSI_STYLES = ("surfaces", "normalized", "filled")

#: The radial coordinates a 1-D equilibrium profile can be drawn against
#: (``coordinate=``).  ``sqrt_phi_norm`` equals ``rho_tor_norm`` by definition
#: (both are the square root of the normalised toroidal flux) and differs
#: only in its source: the stored ``profiles_1d.phi`` when there is one.
#: ``r_major`` runs from the inboard to the outboard midplane crossing of
#: each flux surface, the profile mirrored through the magnetic axis;
#: ``r_minor`` is the midplane half-width ``(r_outboard - r_inboard) / 2``,
#: which equals ``boundary.minor_radius`` at the edge.
PROFILE_COORDINATES = ("rho_tor_norm", "psi_norm", "sqrt_phi_norm", "r_major", "r_minor")

#: Axis labels of the profile coordinates.  ``index`` is what an axis says
#: when no coordinate could be resolved; it is never accepted as a request.
COORDINATE_LABELS = {
    "index": "Profile sample index",
    "rho_tor_norm": r"Normalized Toroidal Flux $\rho_N$",
    "psi_norm": r"Normalized Poloidal Flux $\psi_N$",
    "sqrt_phi_norm": r"Normalized Toroidal Flux $\sqrt{\Phi_N}$",
    "r_major": "Major Radius R [m]",
    "r_minor": "Minor Radius r [m]",
}


#: Axis labels of every coordinate of
#: :data:`vaft.process.profile_gradients.RADIAL_COORDINATES`, the
#: abscissae a profile gradient view can be placed on.
RADIAL_COORDINATE_LABELS = {
    "psi_norm": COORDINATE_LABELS["psi_norm"],
    "rho_pol_norm": r"Normalized Poloidal Flux Radius $\sqrt{\psi_N}$",
    "rho_tor_norm": COORDINATE_LABELS["rho_tor_norm"],
    "r_inboard": r"Inboard Midplane Radius $R_{in}$ [m]",
    "r_outboard": r"Outboard Midplane Radius $R_{out}$ [m]",
    "r_center": r"Midplane Surface Centre $(R_{out}+R_{in})/2$ [m]",
    "r_minor": r"Midplane Minor Radius $r=(R_{out}-R_{in})/2$ [m]",
    "r_minor_norm": r"Normalized Midplane Minor Radius $r/a$",
}

#: Mathtext of each radial coordinate as a derivative variable.
_GRADIENT_VARIABLES = {
    "psi_norm": r"\psi_N",
    "rho_pol_norm": r"\rho_{pol,N}",
    "rho_tor_norm": r"\rho_{tor,N}",
    "r_inboard": r"R_{in}",
    "r_outboard": r"R_{out}",
    "r_center": r"R_c",
    "r_minor": "r",
    "r_minor_norm": "r/a",
}

#: Mathtext of each differentiated profile, by ``source_quantity``.
_GRADIENT_SUBJECTS = {"T_e": "T_e", "n_e": "n_e", "T_i": "T_i"}


def gradient_label(metadata: Mapping[str, Any]) -> tuple[str, str]:
    """``(label, unit)`` of a profile gradient, read from its resolved record.

    The notation follows the record, never the request: ``a/L_{T_i}`` for
    ``a_minor``, ``R_0/L_{T_i}`` for ``R_major_axis``, ``R/L_{T_i}`` for the
    local ``R_major_surface``, ``<symbol>/L_{T_i}`` for a stated ``L_ref``, and
    ``-d ln T_i/dr`` with the inverse unit of the gradient coordinate when no
    reference length multiplies it.  A gradient coordinate other than
    ``r_minor`` is named beside a normalized label, since ``L`` is a decay
    length along it.  ``metadata`` is the record of
    :func:`vaft.process.profile_gradients.profile_gradient`.
    """
    source = str(metadata.get("source_quantity") or "f")
    subject = _GRADIENT_SUBJECTS.get(source, source)
    gradient = str(metadata.get("gradient_coordinate") or "r_minor")
    variable = _GRADIENT_VARIABLES.get(gradient, gradient)
    unit = str(metadata.get("unit") or "1")
    reference = metadata.get("reference_length")
    if not reference:
        label = rf"$-\partial \ln {subject}/\partial {variable}$"
        return label, "" if unit == "1" else unit
    symbol = str(reference.get("symbol") or reference.get("name"))
    label = rf"${symbol}/L_{{{subject}}}$"
    if gradient != "r_minor":
        label += rf" (along ${variable}$)"
    return label, ""


NOTATIONS = ("auto", "plain", "scientific", "scaled_axis", "percent")

_TWO_PI = 2.0 * math.pi

#: The two poloidal-flux storage families, spelled as canonical unit tokens
#: (the IMAS DD stores psi in Wb; legacy equilibria store it per radian,
#: Wb/rad = Wb / 2 pi).  A backend resolves which one an equilibrium stores;
#: the display policy only converts between them.
FLUX_CONVENTIONS = ("Wb", "Wb/rad")

#: Display units that exist only for a subject: the per-radian flux units
#: describe an equilibrium's psi, never a flux loop's or the diamagnetic
#: loop's measured weber.
_SUBJECT_ONLY_UNITS: dict[str, frozenset[str]] = {
    "Wb/rad": frozenset({"equilibrium"}),
    "mWb/rad": frozenset({"equilibrium"}),
}


@dataclass(frozen=True)
class QuantityDisplay:
    """Conversion capability for one physical quantity.

    ``units`` maps each allowed display-unit label to the multiplier from the
    IMAS canonical unit; the canonical unit itself maps to ``1.0``.
    """

    name: str
    canonical_unit: str
    units: Mapping[str, float]
    default: str
    notation: str = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        if self.units.get(self.canonical_unit) != 1.0:
            raise ValueError(
                f"{self.name}: canonical unit {self.canonical_unit!r} must map to 1.0"
            )
        if self.default not in self.units:
            raise ValueError(
                f"{self.name}: default {self.default!r} is not an allowed unit"
            )
        if self.notation not in NOTATIONS:
            raise ValueError(f"{self.name}: unknown notation {self.notation!r}")


_QUANTITIES = (
    QuantityDisplay("current", "A", {"A": 1.0, "kA": 1e-3, "MA": 1e-6}, "kA"),
    QuantityDisplay(
        "current_turns", "A-turns", {"A-turns": 1.0, "kA-turns": 1e-3}, "kA-turns"
    ),
    QuantityDisplay("voltage", "V", {"V": 1.0, "mV": 1e3, "kV": 1e-3}, "V"),
    # Gauss is the working unit of tokamak start-up: a breakdown null is a few
    # gauss and the vertical field a few hundred, where millitesla reads as a
    # decimal fraction.
    QuantityDisplay("magnetic_field", "T", {"T": 1.0, "mT": 1e3, "G": 1e4}, "mT"),
    QuantityDisplay("electric_field", "V/m", {"V/m": 1.0, "mV/m": 1e3}, "V/m"),
    QuantityDisplay(
        "magnetic_flux",
        "Wb",
        {"Wb": 1.0, "mWb": 1e3, "Wb/rad": 1.0 / _TWO_PI, "mWb/rad": 1e3 / _TWO_PI},
        "mWb",
    ),
    # Poloidal flux stored per radian (COCOS 1-8, g-files, legacy VAFT
    # artifacts).  A distinct canonical token keeps the conversion exact and
    # one-directional per call; the per-radian units are offered only where
    # the equilibrium is the subject (see :func:`allowed_units`).
    QuantityDisplay(
        "poloidal_flux",
        "Wb/rad",
        {"Wb/rad": 1.0, "mWb/rad": 1e3, "Wb": _TWO_PI, "mWb": 1e3 * _TWO_PI},
        "mWb/rad",
    ),
    QuantityDisplay("temperature", "eV", {"eV": 1.0, "keV": 1e-3}, "eV"),
    QuantityDisplay(
        "density",
        "m^-3",
        {"m^-3": 1.0, "10^18 m^-3": 1e-18, "10^19 m^-3": 1e-19},
        "10^18 m^-3",
        notation="scaled_axis",
    ),
    QuantityDisplay(
        "line_density",
        "m^-2",
        {"m^-2": 1.0, "10^18 m^-2": 1e-18},
        "10^18 m^-2",
        notation="scaled_axis",
    ),
    QuantityDisplay(
        "pressure",
        "Pa",
        {
            "Pa": 1.0,
            "mPa": 1e3,
            "kPa": 1e-3,
            "Torr": 1.0 / PA_PER_TORR,
            "mTorr": 1e3 / PA_PER_TORR,
        },
        "Pa",
    ),
    QuantityDisplay("energy", "J", {"J": 1.0, "kJ": 1e-3}, "J"),
    QuantityDisplay("power", "W", {"W": 1.0, "kW": 1e-3, "MW": 1e-6}, "kW"),
    QuantityDisplay(
        "current_density", "A/m^2", {"A/m^2": 1.0, "MA/m^2": 1e-6}, "MA/m^2"
    ),
    QuantityDisplay("velocity", "m/s", {"m/s": 1.0, "km/s": 1e-3}, "km/s"),
    QuantityDisplay("time", "s", {"s": 1.0, "ms": 1e3, "us": 1e6}, "s"),
    # A length stays in metres unless asked: a separatrix separation of a few
    # millimetres (#2325) reads in mm, a major radius in m.
    QuantityDisplay("length", "m", {"m": 1.0, "cm": 1e2, "mm": 1e3}, "m"),
    # A dimensional profile gradient, -d ln f/dr.
    QuantityDisplay("inverse_length", "m^-1", {"m^-1": 1.0}, "m^-1"),
)

#: Quantity name -> :class:`QuantityDisplay`.
QUANTITIES: dict[str, QuantityDisplay] = {q.name: q for q in _QUANTITIES}

_CANONICAL_UNIT_TO_QUANTITY = {}
for _q in _QUANTITIES:
    if _q.canonical_unit in _CANONICAL_UNIT_TO_QUANTITY:
        raise ValueError(f"ambiguous canonical unit {_q.canonical_unit!r}")
    _CANONICAL_UNIT_TO_QUANTITY[_q.canonical_unit] = _q.name
del _q

#: (subject, quantity) -> preferred display unit where it differs from the
#: quantity-wide default: a preference is set per (subject, quantity), not
#: per quantity alone, so a vacuum field reads in G and a TF field in T.
SUBJECT_UNIT_DEFAULTS: dict[tuple[str, str], str] = {
    ("tf_coil", "magnetic_field"): "T",
    ("barometry", "pressure"): "Torr",
    ("vacuum", "magnetic_field"): "G",
}

#: (subject, quantity) -> notation override.
SUBJECT_NOTATION_DEFAULTS: dict[tuple[str, str], str] = {
    ("barometry", "pressure"): "scientific",
}


#: Dimensionless quantities that still carry a display convention, keyed by
#: ``(subject, quantity)`` because the stored unit -- nothing at all -- cannot
#: tell ``beta_t`` from ``beta_p``.  Toroidal beta is conventionally read as a
#: percentage; poloidal beta, normalized beta, ``li`` and ``q`` are not, which
#: is why a beta family plot cannot put all three on one shared axis.  The
#: scale applies to what is drawn only; the stored value is never changed.
DIMENSIONLESS_DISPLAY: dict[tuple[str, str], tuple[str, float, str]] = {
    # The beta family: one canonical value per quantity, as the
    # IMAS DD and vaft.formula store it, and only the display differs.  beta_t
    # is a fraction read as a percentage; beta_p is a plain ratio; beta_N
    # keeps its conventional Troyon value -- the 100 and the MA are part of
    # its definition, beta_N = beta_t[%] a[m] B0[T] / Ip[MA] -- and its axis
    # names those units so the number is not mistaken for a fraction.
    ("equilibrium", "beta_t"): ("%", 100.0, "percent"),
    ("equilibrium", "beta_p"): ("", 1.0, "auto"),
    ("equilibrium", "beta_n"): ("%·m·T/MA", 1.0, "auto"),
    # A ratio of a field gradient to the field; the stable window 0 < n < 1.5
    # is quoted in these units and no other, so there is nothing to convert.
    ("vacuum", "decay_index"): ("", 1.0, "auto"),
    # A normalized gradient such as a/L_T: a ratio of lengths,
    # with nothing to convert.
    ("electron_temperature", "gradient"): ("", 1.0, "auto"),
    ("electron_density", "gradient"): ("", 1.0, "auto"),
    ("ion_temperature", "gradient"): ("", 1.0, "auto"),
}


def quantity_for_unit(canonical_unit: str) -> str | None:
    """Map an IMAS canonical unit string to its display quantity, if any.

    Units outside the table (``a.u.``, ``Pa/Wb``, ``T m`` ...) return ``None``:
    they are pass-through quantities with no conversion offered.
    """
    return _CANONICAL_UNIT_TO_QUANTITY.get(canonical_unit)


@dataclass(frozen=True)
class DisplaySpec:
    """The resolved display choice for one plotted quantity.

    ``scale`` multiplies IMAS canonical values into displayed values; ``unit``
    is the matching axis bracket text.  Renderers must use both together.
    """

    quantity: str
    unit: str
    scale: float
    notation: str = "auto"


def _auto_unit(quantity: QuantityDisplay, data: Any, subject: str | None = None) -> str:
    """Pick the allowed unit that puts the median |value| in [1, 1000).

    Only the units the subject may show are searched (``allowed_units``): a
    flux loop's magnitude never lands on a per-radian unit.
    """
    values = np.abs(np.asarray(data, dtype=float).ravel())
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return quantity.default
    magnitude = float(np.median(values))
    permitted = allowed_units(quantity.name, subject)
    candidates = {unit: factor for unit, factor in quantity.units.items() if unit in permitted}
    for unit, factor in sorted(candidates.items(), key=lambda item: -item[1]):
        scaled = magnitude * factor
        if 1.0 <= scaled < 1000.0:
            return unit
    return quantity.default


def allowed_units(quantity_name: str, subject: str | None = None) -> tuple[str, ...]:
    """The display units of ``quantity_name`` a subject may show, in table order.

    Per-radian flux is an equilibrium's business only; every other subject
    sees the quantity's remaining units.
    """
    quantity = QUANTITIES[quantity_name]
    return tuple(
        unit
        for unit in quantity.units
        if unit not in _SUBJECT_ONLY_UNITS or subject in _SUBJECT_ONLY_UNITS[unit]
    )


def _is_display_unit(unit: str) -> bool:
    return any(unit in quantity.units for quantity in QUANTITIES.values())


def resolve_display(
    canonical_unit: str,
    *,
    unit: str | None = None,
    subject: str | None = None,
    quantity: str | None = None,
    data: Any = None,
) -> DisplaySpec:
    """Resolve the display unit/scale/notation for one plotted quantity.

    ``canonical_unit`` is the IMAS storage unit of the data.  ``unit`` may be
    an explicit display unit (always wins), ``"auto"`` (magnitude-based within
    the allowed units, requires ``data``), or ``None`` for the subject/quantity
    default.  Unknown units raise :class:`ValueError` naming the alternatives;
    pass-through quantities accept only their canonical unit.

    Two different notions of "quantity" meet here, so keep them apart:
    :data:`SUBJECT_UNIT_DEFAULTS` and :data:`SUBJECT_NOTATION_DEFAULTS` are
    keyed by the *unit-derived* quantity (``magnetic_field``, from
    :func:`quantity_for_unit`), while ``quantity`` is the *taxonomy* quantity
    of the canonical plot identity (``b_t``, ``beta_t``) and selects only
    :data:`DIMENSIONLESS_DISPLAY`.
    """
    quantity_name = quantity_for_unit(canonical_unit)
    if quantity_name is None:
        convention = DIMENSIONLESS_DISPLAY.get((subject, quantity))
        if convention is not None and not canonical_unit:
            label, factor, notation = convention
            if unit not in (None, "auto", label):
                raise ValueError(
                    f"{subject}/{quantity} is displayed as {label!r}; "
                    f"got unit={unit!r}"
                )
            return DisplaySpec(
                quantity=quantity, unit=label, scale=factor, notation=notation
            )
        # Pass-through: no conversion table for this unit.  A token that is a
        # display unit of some quantity (``"mWb"``, ``"kA"``) is almost
        # certainly a recipe declaring its display unit as canonical, so say so.
        if _is_display_unit(canonical_unit):
            warnings.warn(
                f"{canonical_unit!r} is a display unit, not a canonical storage "
                f"unit; declare the canonical unit and pass unit={canonical_unit!r}",
                stacklevel=2,
            )
        if unit not in (None, "auto", canonical_unit):
            raise ValueError(
                f"no display conversions exist for unit {canonical_unit!r}; "
                f"got unit={unit!r}"
            )
        return DisplaySpec(
            quantity=canonical_unit, unit=canonical_unit, scale=1.0, notation="plain"
        )
    quantity = QUANTITIES[quantity_name]

    notation = quantity.notation
    if subject is not None:
        notation = SUBJECT_NOTATION_DEFAULTS.get((subject, quantity_name), notation)

    if unit is None:
        chosen = None
        if subject is not None:
            chosen = SUBJECT_UNIT_DEFAULTS.get((subject, quantity_name))
        chosen = chosen or quantity.default
    elif unit == "auto":
        if data is None:
            raise ValueError('unit="auto" requires the plotted data')
        chosen = _auto_unit(quantity, data, subject)
    else:
        chosen = unit
    permitted = allowed_units(quantity_name, subject)
    if chosen not in permitted:
        raise ValueError(
            f"unsupported display unit {chosen!r} for {quantity_name} "
            f"[{canonical_unit}]"
            + (f" on subject {subject!r}" if subject and chosen in quantity.units else "")
            + f"; supported units: {', '.join(sorted(permitted))}"
        )
    return DisplaySpec(
        quantity=quantity_name,
        unit=chosen,
        scale=quantity.units[chosen],
        notation=notation,
    )


def subject_display_name(subject: str) -> str:
    """Human-readable subject name for titles: ``b_field_probe`` -> ``B field probe``."""
    text = subject.replace("_", " ")
    return text[:1].upper() + text[1:]


def figure_title(
    heading: str,
    unit: str | None,
    *,
    shot: str | int | None = None,
    time_s: float | None = None,
    coordinates: bool = False,
) -> str:
    """Canonical figure title: ``<Heading> [<unit>] #<shot>``.

    ``heading`` is used verbatim — humanize a subject with
    :func:`subject_display_name` first, so quantity tokens such as ``beta_p``
    keep their underscores.  ``time_s`` appends ``@ <t> s`` for selected-time
    views; ``coordinates`` appends the figure-level channel coordinate
    convention ``— (R [m], Z [m])``.
    """
    parts = [heading]
    if unit:
        parts.append(f"[{unit_markup(unit)}]")
    if shot not in (None, ""):
        parts.append(f"#{shot}")
    title = " ".join(parts)
    if time_s is not None:
        title += f" @ {time_s:g} s"
    if coordinates:
        title += " — (R [m], Z [m])"
    return title


def channel_label(index: int, r: float | None = None, z: float | None = None) -> str:
    """Canonical multi-index channel label: ``[3] (82.0 cm, 0.0 cm)``.

    Positions are given in metres, as IMAS stores them, and rendered in
    centimetres inline so a legend needs no separate unit declaration.
    """
    if r is None or z is None or not (np.isfinite(r) and np.isfinite(z)):
        return f"[{index}]"
    return f"[{index}] ({100 * r:.1f} cm, {100 * z:.1f} cm)"


# The whole exponent token, so "m^2.5" typesets as m$^{2.5}$ rather than
# leaving ".5" stranded outside the superscript.
_EXPONENT = re.compile(r"\^(-?\d+(?:\.\d+)?)")


def unit_markup(unit: str, *, flavor: str = "mathtext") -> str:
    """Render an ASCII unit for a renderer: ``10^18 m^-3`` -> ``10$^{18}$ m$^{-3}$``.

    Presentation only.  The ASCII spelling stays the key of every conversion
    table and the string a caller passes as ``yunit=``; only the label a reader
    sees is typeset.  Units without an exponent come back unchanged.
    ``flavor="html"`` writes ``<sup>``, which is what Plotly reads.
    """
    if flavor == "html":
        return _EXPONENT.sub(lambda m: f"<sup>{m.group(1)}</sup>", str(unit or ""))
    if flavor != "mathtext":
        raise ValueError(f"flavor must be 'mathtext' or 'html'; got {flavor!r}")
    return _EXPONENT.sub(lambda m: f"$^{{{m.group(1)}}}$", str(unit or ""))
