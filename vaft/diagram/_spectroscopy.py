"""Spectroscopy and ionization concept diagrams, with progressive metadata.

``spectroscopy_ionization_stages``
    every ionization stage of an element, the selected one highlighted, with
    ionization and recombination between neighbours;
``spectroscopy_transitions``
    the transition behind one emission term: Bohr-model levels and wavelength
    for a hydrogenic series member, and for any other line only what its label
    declares;
``spectroscopy_energy_levels``
    the hydrogenic level ladder with the Lyman, Balmer and Paschen series;
``spectroscopy_spectrum``
    a set of declared lines on a wavelength axis.

The vocabulary is :mod:`vaft.data.atomic` / :mod:`vaft.data.spectroscopy` (``parse_emission_term``,
``parse_line_label``, ``Species``, ``LineIdentity``) -- the same parser
``emission=`` uses in :mod:`vaft.plot`, so a term that selects a trace
selects the same diagram. Metadata enrichment is progressive: level 0 is the
semantic identity (stage, charge, element); level 1 adds what the data
declares (a wavelength in the IMAS label); hydrogenic lines add Bohr-model
levels (``hydrogenic_energy_level``, ``hydrogenic_transition_wavelength``).
Nothing is fabricated: a many-electron line without a declared wavelength is
drawn without one, and its levels wait for OPEN-ADAS ADF04 / ADF15, which
are extension points, not loaded here.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from vaft.formula.atomic import hydrogenic_energy_level, hydrogenic_transition_wavelength
from vaft.data.atomic import ATOMIC_NUMBERS, charge_state_of, format_species
from vaft.data.atomic import AtomicSpecies as Species
from vaft.data.spectroscopy import SERIES_NAMES, parse_emission_term, parse_line_label
from vaft.data.spectroscopy import SpectralLineIdentity as LineIdentity

from ._concept import box, connector
from ._equations import formula_equation
from ._render import Diagram
from ._scene import Arrow, Label, Polyline, Scene

#: the labels the VEST UV/visible spectrometer declares (``vaft.machine_mapping.spectrometer_uv``);
#: IMAS processed_line syntax, wavelength in Angstrom. A test keeps the two in step.
DECLARED_LABELS = ("H-alpha_6563", "OI_7770", "H-beta_4861", "H-gamma_4340", "CII_4267", "CIII_1909",
                   "OII_3726", "OV_629")
#: Balmer upper level of each series letter (the fusion-diagnostic convention: alpha is 3 -> 2)
BALMER_UPPER = {name: 3 + k for k, name in enumerate(SERIES_NAMES)}


def _check_labels(labels) -> bool:
    if not isinstance(labels, bool):
        raise ValueError(f"labels must be True or False, not {labels!r}")
    return labels


def _note(text: str, x: float, y: float) -> Label:
    return Label((x, y), text, "note", anchor="north", role="note")


def identity(term) -> LineIdentity:
    """The line identity of a term or IMAS label, through the same parsers ``emission=`` uses.

    The emission-term parser first (it keeps the isotope: ``"H-alpha"`` is
    protium), the IMAS label parser second -- which only a stored label such
    as ``"OI_7770"`` reaches; ``emission=`` takes such a label literally.
    """
    if isinstance(term, LineIdentity):
        return term
    # the emission-term parser first (it keeps the isotope: "H-alpha" is protium), the IMAS label parser second
    found = parse_emission_term(term) or parse_line_label(term)
    if found is None:
        raise ValueError(f"{term!r} names no species or line vaft.data.spectroscopy recognises")
    return found


def _stage_text(element: str, stage: int) -> str:
    name = format_species(Species(element, None, stage))  # vaft.data.atomic's own notation
    q = charge_state_of(stage)
    return f"{name}\\\\ $\\mathrm{{{element}}}^{{{q}+}}$" if q else f"{name}\\\\ neutral"


def spectroscopy_ionization_stages(term="C III", *, labels: bool = True) -> Diagram:
    r"""All ionization stages of an element, the one a term names highlighted.

    ``term`` is anything :mod:`vaft.data.spectroscopy` parses -- ``"C III"``,
    ``"C2+"``, ``"carbon"``, ``"CIII_1909"``. Stage $s$ is charge $s - 1$
    (C III is C$^{2+}$); hydrogen isotopes are hydrogen with a mass number,
    not elements of their own. Arrows: ionization to the right, recombination
    to the left. Elements with more than twelve stages show the first ten and
    the fully stripped ion. Semantic only: no atomic data are needed.
    """
    labels = _check_labels(labels)
    ident = identity(term)
    element = "H" if ident.species.element in ("D", "T") else ident.species.element
    Z = ATOMIC_NUMBERS[element]
    selected = ident.species.ionization_stage
    if selected is None and ident.series is not None:
        selected = 1  # a hydrogen series member is a line of the neutral atom
    stages = list(range(1, Z + 2))
    if len(stages) > 12:
        head = stages[:9]
        if selected is not None and selected > 9 and selected < Z + 1:
            stages = head + [None, selected, None, Z + 1]  # keep the named stage in view
        else:
            stages = head + [None, Z + 1]
    items: List = []
    boxes = []
    for k, stage in enumerate(stages):
        x = 1.3 + 2.9 * k
        if stage is None:
            items.append(Label((x, 0.0), "$\\cdots$", "label", role="ellipsis"))
            boxes.append(None)
            continue
        b = box(x, 0.0, 2.1, 1.3, _stage_text(element, stage), role=f"stage:{stage}", latex=True)
        items += list(b.items)
        if stage == selected:  # the stage the term names: outlined in red
            items.append(Polyline.of([(x - 1.15, -0.75), (x + 1.15, -0.75), (x + 1.15, 0.75), (x - 1.15, 0.75)],
                                     "trough", role="selected", closed=True))
        boxes.append(b)
    for a, b in zip(boxes[:-1], boxes[1:]):
        if a is None or b is None:
            continue
        items.append(Arrow((a.x + 1.1, 0.3), (b.x - 1.1, 0.3), "connector", role="ionization"))
        items.append(Arrow((b.x - 1.1, -0.3), (a.x + 1.1, -0.3), "connector", role="recombination"))
    if labels:
        mass = ident.species.mass_number
        name = {1: "hydrogen", 2: "deuterium", 3: "tritium"}.get(mass, element) if element == "H" else element
        items += [
            Label((1.3 + 1.45 * (len(stages) - 1), 1.1), f"{name}: ionization stages (upper arrows: ionization, "
                  "lower: recombination)", "label", anchor="south", role="title"),
            _note(f"Stage $s$ = charge $s - 1$; highlighted: {term!s} as parsed by vaft.data.spectroscopy. Semantic "
                  "only: no atomic data used", 1.3 + 1.45 * (len(stages) - 1), -1.1),
        ]
    return Diagram("spectroscopy_ionization_stages", Scene(tuple(items)),
                   model={"identity": ident, "element": element, "stages": stages, "selected": selected})


def _balmer(ident: LineIdentity):
    """(n_upper, n_lower) of a hydrogen series term, or None."""
    if ident.species.element in ("H", "D", "T") and ident.series in BALMER_UPPER:
        return BALMER_UPPER[ident.series], 2
    return None


def spectroscopy_transitions(term="H-alpha", *, labels: bool = True) -> Diagram:
    r"""The transition behind one emission term, with no more metadata than exists.

    A hydrogen series member (``"H-alpha"``, ``"D-beta"``, ``"H-alpha_6563"``)
    is a Balmer line: its levels $n = 3, 4, \ldots \to 2$ and vacuum wavelength
    are the Bohr-model values (``hydrogenic_energy_level``,
    ``hydrogenic_transition_wavelength``, with the isotope's reduced mass;
    an unspecified isotope is taken as protium). Any
    other line (``"OI_7770"``, ``"C III"``) is drawn as an unnamed upper and
    lower level of its ionization stage, with the wavelength only if its label
    declares one; level identities would need ADF04, photon emissivities
    ADF15.
    """
    labels = _check_labels(labels)
    ident = identity(term)
    element = "H" if ident.species.element in ("D", "T") else ident.species.element
    stage = ident.species.ionization_stage
    if stage is not None and stage == ATOMIC_NUMBERS[element] + 1:
        raise ValueError(f"{term!r} is a fully stripped ion: it has no bound levels and emits no lines")
    pair = _balmer(ident)
    if pair is None and element == "H":
        raise ValueError(f"{term!r} names hydrogen but no line: pass a series member such as 'H-alpha' or 'D-beta'")
    items: List = []
    model = {"identity": ident, "hydrogenic": pair is not None}
    if pair is not None:
        n_u, n_l = pair
        assumed = ident.species.mass_number is None
        mass = ident.species.mass_number or 1  # an unspecified hydrogen isotope is taken as protium
        model["source"] = "vaft.formula.atomic: Bohr model with the reduced mass" + (", protium assumed" if assumed else "")
        E_u, E_l = hydrogenic_energy_level(n_u, 1, mass), hydrogenic_energy_level(n_l, 1, mass)
        lam = hydrogenic_transition_wavelength(n_u, n_l, 1, mass)
        scale = 6.0 / abs(E_l)
        y_u, y_l = 6.0 + scale * E_u + 2.0, 6.0 + scale * E_l + 2.0
        items += [Polyline.of([(0.0, y_u), (5.0, y_u)], "boundary", role="level:upper"),
                  Polyline.of([(0.0, y_l), (5.0, y_l)], "boundary", role="level:lower"),
                  Polyline.of([(0.0, 8.0), (5.0, 8.0)], "approx", role="ionization_limit"),
                  Arrow((2.5, y_u), (2.5, y_l), "drift", role="transition")]
        model.update({"n_upper": n_u, "n_lower": n_l, "E_upper_eV": E_u, "E_lower_eV": E_l, "wavelength_m": lam})
        if labels:
            items += [Label((5.2, y_u), f"$n = {n_u}$, ${E_u:.3f}$ eV", "small label", anchor="west", role="level"),
                      Label((5.2, y_l), f"$n = {n_l}$, ${E_l:.3f}$ eV", "small label", anchor="west", role="level"),
                      Label((5.2, 8.0), "ionization limit, 0 eV", "small label", anchor="west", role="level"),
                      Label((2.7, 0.5 * (y_u + y_l)), f"$\\lambda = {lam * 1e9:.1f}$ nm (vacuum, Bohr)", "small label",
                            anchor="west", role="wavelength")]
            declared = ident.wavelength_angstrom
            if declared:
                items.append(Label((2.7, 0.5 * (y_u + y_l) - 0.5), f"label declares {declared / 10:g} nm (air, by convention)",
                                   "small label", anchor="west", role="wavelength_declared"))
            title = (f"{format_species(ident.species)}-{ident.series}: Balmer $n = {n_u} \\to {n_l}$"
                     + (" (protium assumed)" if assumed else ""))
            items += [Label((2.5, 8.6), title, "label", anchor="south", role="title"),
                      Label((2.5, -0.3), f"$\\displaystyle {formula_equation(hydrogenic_transition_wavelength)}$",
                            "formula box", anchor="north", role="equations")]
    else:
        items += [Polyline.of([(0.0, 5.0), (5.0, 5.0)], "boundary", role="level:upper"),
                  Polyline.of([(0.0, 1.5), (5.0, 1.5)], "boundary", role="level:lower"),
                  Arrow((2.5, 5.0), (2.5, 1.5), "drift", role="transition")]
        lam = ident.wavelength_angstrom
        model["wavelength_m"] = lam * 1e-10 if lam else None
        model["source"] = "the IMAS processed_line label" if lam else None
        if labels:
            stage = ident.species.ionization_stage
            who = format_species(ident.species)
            items += [Label((5.2, 5.0), "upper level (not identified)", "small label", anchor="west", role="level"),
                      Label((5.2, 1.5), "lower level (not identified)", "small label", anchor="west", role="level"),
                      Label((2.7, 3.25), f"$\\lambda = {lam / 10:g}$ nm, as declared" if lam else
                            "$\\lambda$ not declared", "small label", anchor="west", role="wavelength"),
                      Label((2.5, 5.6), f"{who}" + ((f" (charge {charge_state_of(stage)}+)" if charge_state_of(stage)
                                                     else " (neutral)") if stage else "")
                            + ": a line of this stage", "label", anchor="south", role="title"),
                      _note("Levels need ADF04, emissivity ADF15 (extension points, not loaded); nothing here is "
                            "invented", 2.5, 0.8)]
    if labels and pair is not None:
        items.append(_note("Bohr-model levels with the reduced mass (no fine structure, about 0.02 nm here); vacuum "
                           "wavelength -- tabulated visible lines are in air", 2.5, -1.9))
    return Diagram("spectroscopy_transitions", Scene(tuple(items)), model=model)


def spectroscopy_energy_levels(term="H-alpha", *, n_max: int = 7, labels: bool = True) -> Diagram:
    r"""The hydrogenic level ladder, with the Lyman, Balmer and Paschen series.

    Levels $n = 1\ldots$ ``n_max`` of ``hydrogenic_energy_level`` for the
    term's isotope, drawn to scale in energy; downward arrows for the first
    members of the Lyman ($\to 1$, UV), Balmer ($\to 2$, visible) and Paschen
    ($\to 3$, IR) series, the term's own transition highlighted. Hydrogenic
    only: many-electron level structure needs ADF04 and raises here.
    """
    labels = _check_labels(labels)
    ident = identity(term)
    if ident.species.element not in ("H", "D", "T"):
        raise ValueError(f"{term!r} is not hydrogenic: its levels need OPEN-ADAS ADF04 data, not loaded here")
    if ident.species.ionization_stage not in (None, 1):
        raise ValueError(f"{term!r} is a bare nucleus: it has no bound levels")
    if isinstance(n_max, bool) or not isinstance(n_max, int) or not 4 <= n_max <= 10:
        raise ValueError(f"n_max must be an integer from 4 to 10, not {n_max!r}")
    mass = ident.species.mass_number or 1  # an unspecified hydrogen isotope is taken as protium
    E = {n: hydrogenic_energy_level(n, 1, mass) for n in range(1, n_max + 1)}
    scale = 7.0 / abs(E[1])

    def y(e):
        return 7.5 + scale * e

    items: List = [Polyline.of([(0.0, y(0.0)), (11.0, y(0.0))], "approx", role="ionization_limit")]
    for n, e in E.items():
        items.append(Polyline.of([(0.0, y(e)), (11.0, y(e))], "surface" if n > 3 else "boundary", role=f"level:{n}"))
    selected = _balmer(ident)
    series = {"Lyman": (1, 0.8), "Balmer": (2, 4.3), "Paschen": (3, 8.0)}
    lines = []
    for name, (n_l, x0) in series.items():
        for k, n_u in enumerate(range(n_l + 1, min(n_l + 4, n_max + 1))):
            x = x0 + 0.6 * k
            style = "drift" if (n_u, n_l) == selected else "connector"
            items.append(Arrow((x, y(E[n_u])), (x, y(E[n_l])), style, role=f"line:{name}:{n_u}"))
            lines.append((name, n_u, n_l, hydrogenic_transition_wavelength(n_u, n_l, 1, mass)))
    if labels:
        for n, e in E.items():
            if n <= 3:
                items.append(Label((11.2, y(e)), f"$n = {n}$: ${e:.2f}$ eV", "small label", anchor="west",
                                   role="level"))
        items.append(Label((11.2, y(0.0) + 0.05), "$n \\to \\infty$: 0 eV", "small label", anchor="south west",
                           role="level"))
        for name, (n_l, x0) in series.items():
            band = {"Lyman": "UV", "Balmer": "visible", "Paschen": "IR"}[name]
            items.append(Label((x0 + 0.6, y(E[n_l]) - 0.25), f"{name} ({band})", "small label", anchor="north",
                               role="series"))
        items += [Label((5.5, y(0.0) + 0.3), f"{format_species(ident.species)}: hydrogenic levels"
                        + (f", red: {ident.label}" if selected else ""), "label", anchor="south", role="title"),
                  _note("Bohr levels with the reduced mass (hydrogenic\\_energy\\_level); no fine structure", 5.5,
                        y(E[1]) - 0.9)]
    return Diagram("spectroscopy_energy_levels", Scene(tuple(items)),
                   model={"identity": ident, "levels": E, "lines": lines, "selected": selected,
                          "source": "vaft.formula.atomic: Bohr model with the reduced mass"
                                    + (", protium assumed" if ident.species.mass_number is None else "")})


def spectroscopy_spectrum(line_labels: Optional[Sequence[str]] = None, *, labels: bool = True) -> Diagram:
    r"""Declared spectral lines on a wavelength axis, each at the wavelength its label states.

    ``line_labels`` are IMAS ``processed_line.label`` strings or emission
    terms (default: the lines the VEST spectrometer declares,
    ``DECLARED_LABELS``). A line is placed at the wavelength in its label; a
    hydrogen series member without one at its computed vacuum wavelength
    (dashed); any other line without a wavelength is listed, not placed. The
    frames differ: declared wavelengths follow the spectroscopic convention
    (air above 200 nm, vacuum below), computed ones are vacuum -- a 0.18 nm
    difference at H-alpha, invisible here but not negligible for H/D
    separation. Log wavelength axis, 50 to 1000 nm.
    """
    labels = _check_labels(labels)
    line_labels = tuple(DECLARED_LABELS if line_labels is None else line_labels)
    W = 16.0
    lo, hi = math.log10(50.0), math.log10(1000.0)

    def x(nm):
        return W * (math.log10(nm) - lo) / (hi - lo)

    items: List = [Arrow((0.0, 0.0), (W + 0.4, 0.0), "chart axis", role="axis")]
    for nm in (50, 100, 200, 500, 1000):
        items.append(Polyline.of([(x(nm), 0.0), (x(nm), -0.15)], "tick", role="tick"))
        if labels:
            items.append(Label((x(nm), -0.25), f"{nm}", "small label", anchor="north", role="tick"))
    placed, unplaced = [], []
    for k, lab in enumerate(line_labels):
        ident = identity(lab)
        if ident.wavelength_angstrom:
            nm, source = ident.wavelength_angstrom / 10.0, "declared"
        elif _balmer(ident):
            n_u, n_l = _balmer(ident)
            nm, source = hydrogenic_transition_wavelength(n_u, n_l, 1, ident.species.mass_number or 1) * 1e9, "computed"
        else:
            unplaced.append(lab)
            continue
        placed.append((lab, nm, source))
    placed.sort(key=lambda r: r[1])
    # label positions: at the line, pushed right to keep 0.6 cm between neighbours, joined by a leader
    label_x: List[float] = []
    for _lab, nm, _src in placed:
        label_x.append(max(x(nm), label_x[-1] + 0.6) if label_x else x(nm))
    h = 1.6
    for (lab, nm, source), lx in zip(placed, label_x):
        items.append(Polyline.of([(x(nm), 0.0), (x(nm), h)], "component real" if source == "declared" else "approx",
                                 role=f"line:{lab}"))
        if labels:
            items.append(Polyline.of([(x(nm), h), (lx, h + 0.45)], "leader line", role=f"leader:{lab}"))
            items.append(Label((lx - 0.05, h + 0.5), lab.replace("_", "\\_"), "small label,rotate=50",
                               anchor="south west", role=f"line:{lab}"))
    if labels:
        items += [Label((W / 2, -0.8), "wavelength [nm], log scale", "small label", anchor="north", role="axis"),
                  Label((W / 2, 4.3), "spectral lines", "label", anchor="south", role="title"),
                  _note("Each at the wavelength its label declares (air above 200 nm by convention)"
                        + ("; dashed: computed vacuum wavelength" if any(src == "computed" for *_x, src in placed)
                           else "")
                        + (f"; not placed (no wavelength): {', '.join(unplaced)}" if unplaced else ""), W / 2, -1.4)]
    return Diagram("spectroscopy_spectrum", Scene(tuple(items)),
                   model={"placed": placed, "unplaced": unplaced, "labels": line_labels})


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = (
    "spectroscopy_ionization_stages", "spectroscopy_transitions", "spectroscopy_energy_levels",
    "spectroscopy_spectrum",
)

#: The committed reference SVGs this module's builders draw: asset file name -> (builder, keyword
#: arguments). :data:`vaft.diagram.build.CANONICAL` collects them.
CANONICAL_ASSETS = {
    "spectroscopy_ionization_stages.svg": ("spectroscopy_ionization_stages", {"term": "C III"}),
    "spectroscopy_transitions_h_alpha.svg": ("spectroscopy_transitions", {"term": "H-alpha"}),
    "spectroscopy_transitions_oi_7770.svg": ("spectroscopy_transitions", {"term": "OI_7770"}),
    "spectroscopy_energy_levels.svg": ("spectroscopy_energy_levels", {"term": "D-alpha"}),
    "spectroscopy_spectrum.svg": ("spectroscopy_spectrum", {}),
}
