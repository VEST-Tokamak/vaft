"""Inductive magnetic sensors: the measurement chain, the coil's frequency response and the integrator.

Three figures for the shared base of every inductive diagnostic (#2385):

* :func:`inductive_sensor_chain` -- the pick-up coil, its equivalent
  circuit (EMF, coil impedance, cable capacitance, integrator, digitizer)
  and the chain from field to calibrated observable, with what each stage
  can get wrong.  It separates what is measured (a voltage) from what is
  inferred (a field, flux or current).
* :func:`inductive_coil_rlc_bode` -- the gain and phase lag of the coil
  circuit against frequency for four damping regimes, its step response,
  and the L-C energy exchange behind resonance and ringing, computed by
  :func:`vaft.formula.inductive_sensor.coil_rlc_transfer`,
  :func:`~vaft.formula.inductive_sensor.coil_rlc_peak` and
  :func:`~vaft.formula.inductive_sensor.coil_rlc_step_response`.
* :func:`integrator_response_and_drift` -- the ideal and leaky integrator
  circuits, why a rebuilt field drifts under a constant one, how much of an
  ideal integration a leaky, a passive RC and a trapezoidal digital
  integrator deliver, and how a constant offset accumulates.

The physics is in :mod:`vaft.formula.inductive_sensor`; the circuit symbols
are the plain polylines of :mod:`vaft.diagram._circuit`.  The phase panel
shows the *lag* of the output behind the input, a physical delay that needs
no Fourier sign convention (the convention itself is the one ratified on
#2385: $e^{+i\\omega t}$, $H(s = +i\\omega)$).

The figures carry no citation marks; the sources of what they show are
listed here and in each builder.

References
----------
.. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
   Cambridge University Press (2002), ch. 2: Faraday pick-up coils, coil
   polarity and finite size, coil and cable circuit, passive and active
   integrators and their drift, Rogowski coils (enclosed current), vessel
   and eddy currents, calibration.
.. [2] E. J. Strait, "Magnetic diagnostic system of the DIII-D tokamak",
   Rev. Sci. Instrum. 77, 023502 (2006): coil frequency response, cable
   pick-up, integrator drift in practice.
.. [3] E. J. Strait, E. D. Fredrickson, J.-M. Moret and M. Takechi,
   "Chapter 2: Magnetic Diagnostics", Fusion Sci. Technol. 53(2), 304-334
   (2008): passive and active integrator transfer functions (Eqs. 8-9).
.. [4] J.-M. Moret et al., "Magnetic measurements on the TCV tokamak",
   Rev. Sci. Instrum. 69, 2333-2348 (1998): probe transfer function in the
   Laplace variable (Eqs. 3-4).
.. [5] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal
   Processing*, 3rd ed., Pearson (2010): the trapezoidal (bilinear)
   integrator and sampling.
.. [6] K. Ogata, *Modern Control Engineering*, 5th ed., Prentice Hall
   (2010), secs. 5-3 and 7-2: step response, resonant peak and resonant
   frequency of a second-order system.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from vaft.formula.inductive_sensor import (
    coil_rlc_peak,
    coil_rlc_step_response,
    coil_rlc_transfer,
    integrator_offset_drift,
    integrator_transfer,
    trapezoid_integrator_gain_ratio,
)

from . import _circuit as cc
from ._chart import CHART_HEIGHT, CHART_WIDTH, Chart, render_chart
from ._concept import Box, box
from ._render import Diagram
from ._scene import Arrow, Label, Marker, Polyline, Scene

#: what a stage can get wrong: small grey text under its box
CAVEAT_STYLE = "concept plain,font=\\small,text=black!65,align=center"
#: a stage's band: the measured voltages or the physics and inference either side
BAND_STYLE = "concept band"

#: axis titles at one size, a step above the tick numbers (the template's chart titles are \LARGE)
AXIS_FONT = "\\large"
#: region labels inside a chart
REGION_STYLE = "small label"


def _axis_titles(scene: Scene) -> Scene:
    """``scene`` with its chart axis titles set at :data:`AXIS_FONT`."""
    out = []
    for item in scene.items:
        if isinstance(item, Label) and item.style in ("xlabel", "ylabel"):
            item = replace(item, style=f"{item.style},font={AXIS_FONT}")
        out.append(item)
    return Scene(tuple(out))


def _legend_row(items: List, entries, x_centre: float, y: float, pitch: float) -> None:
    """One row of (style, text) legend samples centred on ``x_centre``."""
    x0 = x_centre - 0.5 * pitch * len(entries)
    for i, (style, text) in enumerate(entries):
        x = x0 + i * pitch
        items.append(Polyline.of([(x, y), (x + 0.8, y)], style, role="legend"))
        items.append(Label((x + 0.95, y), text, "small label", anchor="west", role="legend"))


def _check_labels(labels) -> None:
    if not isinstance(labels, bool):
        raise ValueError(f"labels must be True or False, not {labels!r}")


# ----------------------------------------------------------------------------- the measurement chain

#: (key, box text, caveat under the box, band) of each stage, left to right
_STAGES: Tuple[Tuple[str, str, str, str], ...] = (
    ("field", "Field at the coil\\\\$B_n(t)$",
     "vessel and eddy\\\\currents add field", "physics"),
    ("coil", "Pick-up coil\\\\$N$ turns, area $A$",
     "polarity, alignment,\\\\finite size", "measured"),
    ("circuit", "Coil and cable\\\\$L$, $R$, $C$",
     "self-resonance $f_0$,\\\\cable pick-up", "measured"),
    ("integrator", "Integrator\\\\$R_i$, $C_i$",
     "offset drift, leak;\\\\or integrate after\\\\digitizing", "measured"),
    ("digitizer", "Digitizer\\\\rate $f_s$",
     "anti-alias filter,\\\\sampling", "measured"),
    ("observable", "Calibrated\\\\$B_n$ or $\\Phi$",
     "calibration of $NA$\\\\(Helmholtz pair)", "inferred"),
)
_BANDS = {"physics": "Physics", "measured": "Measured: a voltage", "inferred": "Inferred"}
_STEP = 3.75   # column pitch [cm]
_BOX_W, _BOX_H = 3.15, 1.5
#: the pick-up coil of the illustration: centre, length, radius, turns [cm, cm, cm, -]
_COIL = ((3.2, 6.1), 3.0, 1.2, 6)
#: the sensor illustration's own line styles (inline: no other figure uses them)
_SENSOR_COIL = "islanddark,line width=1.6pt"
_SENSOR_AREA = "fill=qblue!22,draw=islanddark!60,line width=0.6pt"
_FIELD_LINE = "->,driftred,line width=1.1pt"
_SENSOR_TEXT = "concept plain,font=\\normalsize,align=center"


def _sensor_illustration(items: List) -> Dict[str, Tuple[float, float]]:
    """The pick-up coil itself: N turns of area A threaded by B_n, its flux and its terminal voltage."""
    (cx, cy), length, radius, turns = _COIL
    tilt = 0.25 * radius
    left = cx - 0.5 * length + tilt                  # the axis position of the first turn's ellipse
    right = cx + 0.5 * length - tilt
    # the area of one turn, shaded where the field enters the coil
    theta = np.linspace(0.0, 2 * np.pi, 97)
    items.append(Polyline.of(np.c_[left + tilt * np.sin(theta), cy + radius * np.cos(theta)], _SENSOR_AREA,
                             role="sensor:area", closed=True))
    # field lines B_n threading the coil along its axis (normal to the turns)
    for dy in (-0.55, 0.0, 0.55):
        items.append(Arrow((cx - 0.5 * length - 1.4, cy + dy), (cx + 0.5 * length + 1.2, cy + dy), _FIELD_LINE,
                           role="sensor:field"))
    items += cc.pickup_coil((cx, cy), length=length, radius=radius, turns=turns, style=_SENSOR_COIL,
                            role="sensor:coil")
    # both ends of the winding come out at the top; leads up to the two terminals
    top = cy + radius
    term_y = top + 0.75
    plus, minus = (left, term_y), (right, term_y)
    items.append(Polyline.of([(left, top), plus], _SENSOR_COIL, role="sensor:lead"))
    items.append(Polyline.of([(right, top), minus], _SENSOR_COIL, role="sensor:lead"))
    for at in (plus, minus):
        items.append(Marker(at, "o", "black", role="sensor:terminal"))
    items.append(Label((left - 0.18, term_y), "$+$", _SENSOR_TEXT, anchor="east", role="sensor:terminal"))
    items.append(Label((right + 0.18, term_y), "$-$", _SENSOR_TEXT, anchor="west", role="sensor:terminal"))
    items.append(Label((cx, term_y + 0.05), "$V = -\\,\\mathrm{d}\\Phi/\\mathrm{d}t$", _SENSOR_TEXT,
                       anchor="south", role="sensor:emf"))
    # what the symbols are
    items.append(Label((cx - 0.5 * length - 1.5, cy + 0.55), "$B_n$", "small label,text=driftred", anchor="east",
                       role="sensor:field"))
    items.append(Label((cx - 0.5 * length - 1.5, cy - 0.15), "\\begin{tabular}{r}field normal\\\\to the turns"
                       "\\end{tabular}", "small label,text=driftred", anchor="east", role="sensor:field"))
    items.append(Label((left - 0.1, cy - radius - 0.15), "area $A$", "small label,text=islanddark", anchor="north east",
                       role="sensor:area"))
    items.append(Label((right + 0.1, cy - radius - 0.15), f"$N = {turns}$ turns", "small label,text=islanddark",
                       anchor="north west", role="sensor:coil"))
    items.append(Label((cx, cy - radius - 0.85), "linked flux $\\Phi = N A B_n$", _SENSOR_TEXT, anchor="north",
                       role="sensor:flux"))
    return {"coil": (cx, cy), "plus": plus, "minus": minus}


#: a section bracket under the circuit: which physical object each part of the schematic is
_SECTION_STYLE = "black!50,line width=0.7pt"
#: what an element is, in words, beside its symbol
_ROLE_STYLE = "small label,text=black!60,font=\\footnotesize,align=center"


def _section(items: List, x0: float, x1: float, y: float, text: str) -> None:
    """A bracket from ``x0`` to ``x1`` at height ``y`` naming the physical object above it."""
    items.append(Polyline.of([(x0, y + 0.15), (x0, y), (x1, y), (x1, y + 0.15)], _SECTION_STYLE,
                             role="circuit:section"))
    items.append(Label((0.5 * (x0 + x1), y - 0.1), text, "small label,text=black!70", anchor="north",
                       role="circuit:section"))


def _equivalent_circuit(items: List, x0: float, y: float) -> Dict[str, Tuple[float, float]]:
    """The coil's equivalent circuit from ``x0`` along ``y``: EMF, coil impedance, cable C, integrator, digitizer."""
    g = y - 1.9                                        # ground rail height
    parts: Dict[str, Tuple[float, float]] = {}
    xs = x0 + 0.6                                      # the induced EMF, + at the top
    items += cc.emf_source((xs, y), (xs, g))
    items.append(Label((xs - 0.4, 0.5 * (y + g)), "\\begin{tabular}{r}$V$\\\\induced\\\\EMF\\end{tabular}",
                       _ROLE_STYLE + ",text=black", anchor="east", role="circuit:V"))
    # the coil's own impedance: L and R in series, the EMF outside it
    xl, xr, xe = xs + 0.55, xs + 2.15, xs + 3.75
    items.append(cc.wire([(xs, y), (xl, y)]))
    items += cc.inductor((xl, y), (xr, y), body=0.9)
    items.append(Label((0.5 * (xl + xr), y + 0.3), "$L$", "small label", anchor="south", role="circuit:L"))
    items.append(Label((0.5 * (xl + xr), y - 0.3), "self-\\\\inductance", _ROLE_STYLE, anchor="north",
                       role="circuit:L"))
    items += cc.resistor((xr, y), (xe, y), body=0.9)
    items.append(Label((0.5 * (xr + xe), y + 0.25), "$R$", "small label", anchor="south", role="circuit:R"))
    items.append(Label((0.5 * (xr + xe), y - 0.3), "ohmic\\\\resistance", _ROLE_STYLE, anchor="north",
                       role="circuit:R"))
    zx0, zx1, zy0, zy1 = xl - 0.2, xe + 0.15, y - 1.2, y + 1.45
    items.append(Polyline.of([(zx0, zy0), (zx1, zy0), (zx1, zy1), (zx0, zy1)],
                             "black!55,densely dashed,line width=0.8pt", role="circuit:impedance", closed=True))
    items.append(Label((0.5 * (zx0 + zx1), zy1 + 0.05), "Coil impedance", "small label", anchor="south",
                       role="circuit:impedance"))
    items.append(Label((0.5 * (zx0 + zx1), y + 0.85), "$Z_\\mathrm{coil} = R + i\\omega L$", "small label",
                       anchor="south", role="circuit:impedance"))
    parts["coil"] = (xr, y)
    # the cable's shunt capacitance, across which the acquisition takes its voltage
    xcap = xe + 0.9
    xin = xcap + 2.4                                   # where the integrator's input resistor starts
    items.append(cc.wire([(xe, y), (xin, y)]))
    items.append(cc.junction((xcap, y)))
    items.append(Label((xcap, y + 0.12), "$V_C$", "small label", anchor="south", role="circuit:VC"))
    items += cc.capacitor((xcap, y), (xcap, g))
    items.append(Label((xcap + 0.35, 0.5 * (y + g) + 0.35), "$C$ (shunt)", "small label", anchor="west",
                       role="circuit:C"))
    items.append(Label((xcap + 0.35, 0.5 * (y + g) - 0.25), "$Z_C = 1/i\\omega C$", "small label", anchor="west",
                       role="circuit:C"))
    parts["shunt"] = (xcap, y)
    # an inverting integrator: its input resistor is the coil's load (the inverting input is a virtual ground)
    amp = cc.opamp((xin + 2.6, y - 0.3), width=1.05, height=1.2)
    minus, plus, out = amp.terminals["minus"], amp.terminals["plus"], amp.terminals["out"]
    node = minus[0] - 0.35
    items += cc.resistor((xin, y), (node, y), body=0.6, amplitude=0.11)
    items.append(Label((0.5 * (xin + node), y - 0.2), "$R_i = R_\\mathrm{load}$", "small label", anchor="north",
                       role="circuit:Ri"))
    items.append(Label((0.5 * (xin + node), y - 0.72), "input loading", _ROLE_STYLE, anchor="north",
                       role="circuit:Ri"))
    items.append(cc.wire([(node, y), minus]))
    items.append(cc.junction((node, y)))
    items += list(amp.items)
    items.append(cc.wire([plus, (plus[0] - 0.2, plus[1]), (plus[0] - 0.2, g)]))
    top, leak = y + 0.85, y + 1.75
    xo = out[0] + 0.3
    items.append(cc.wire([(node, y), (node, top)]))
    items += cc.capacitor((node, top), (xo, top), gap=0.14, plate_length=0.45)
    items.append(Label((0.5 * (node + xo), top + 0.25), "$C_i$", "small label", anchor="south", role="circuit:Ci"))
    items.append(cc.wire([(node, top), (node, leak)], style=cc.OPTIONAL))
    items += cc.resistor((node, leak), (xo, leak), body=0.6, amplitude=0.11, style=cc.OPTIONAL)
    items.append(cc.wire([(xo, top), (xo, leak)], style=cc.OPTIONAL))
    items.append(Label((0.5 * (node + xo), leak + 0.2), "leak $R_\\mathrm{leak}$", "small label,text=black!60",
                       anchor="south", role="circuit:Rleak"))
    items.append(cc.wire([out, (xo, out[1]), (xo, top)]))
    items.append(cc.junction((xo, out[1])))
    parts["integrator"] = (node, y)
    adc = box(xo + 2.1, out[1], 2.3, 0.9, "Digitizer, $f_s$", latex=True, role="circuit:adc", style="concept leaf")
    items += list(adc.items)
    items.append(Arrow((xo, out[1]), (adc.x - 0.5 * adc.width - 0.08, out[1]), "->,black,line width=0.9pt",
                       role="circuit:to_adc"))
    parts["adc"] = (adc.x, adc.y)
    items.append(cc.wire([(xs, g), (plus[0] - 0.2, g)]))
    items.append(cc.junction((xcap, g)))
    xg = 0.5 * (xcap + 0.35 + plus[0] - 0.2) + 0.6
    items += cc.ground((xg, g), lead=0.25)
    items.append(cc.junction((xg, g)))
    # which physical object each part of the schematic is
    yb = g - 0.95
    _section(items, xs - 0.45, zx1, yb, "coil")
    _section(items, xcap - 0.45, xcap + 1.95, yb, "cable: parasitic $C$")
    _section(items, xin - 0.1, xo + 0.25, yb, "integrator")
    _section(items, adc.x - 0.5 * adc.width, adc.x + 0.5 * adc.width, yb, "acquisition")
    # the voltage the integrator takes, over the EMF: the transfer function of the Bode figure
    items.append(Label((0.5 * (xs + xo), yb - 0.75),
                       "$H(s) = \\dfrac{V_C}{V} = \\dfrac{Z_\\mathrm{sh}}{Z_\\mathrm{coil} + Z_\\mathrm{sh}}$,"
                       "\\quad $Z_\\mathrm{sh} = Z_C \\parallel R_\\mathrm{load}$\\quad (the next figure's $H$)",
                       "small label", anchor="north", role="circuit:transfer"))
    parts["ground"] = (xg, g)
    return parts


def inductive_sensor_chain(*, labels: bool = True) -> Diagram:
    r"""The pick-up coil, its equivalent circuit, and the chain from field to calibrated observable.

    The top row is the sensor itself: a coil of $N$ turns, each of area $A$,
    threaded by the field component $B_n$ normal to its turns.  The coil
    links the flux $\Phi = N A B_n$, and Faraday's law puts the voltage
    $V = -\mathrm{d}\Phi/\mathrm{d}t$ across its two terminals, the $+$
    terminal fixed by the winding sense.  Beside it is the coil's equivalent
    circuit, each part bracketed by the physical object it belongs to.  The
    coil is the induced EMF $V$ in series with the coil's own impedance
    $Z_\mathrm{coil} = R + i\omega L$: its self-inductance $L$ and the
    ohmic resistance $R$ of the winding, inside the dashed box.  The EMF is
    drawn outside that box because it is the source; the impedance is what
    the signal passes through.  The cable adds a parasitic shunt capacitance
    $C$, with $Z_C = 1/i\omega C$, and the acquisition takes its voltage
    $V_C$ across it.  The integrator's input resistor $R_i$ is the
    acquisition's input loading $R_\mathrm{load}$, because the op-amp's
    inverting input is a virtual ground; $C_i$ is the integrating capacitor
    and $R_\mathrm{leak}$ an optional leak.  The digitizer completes the
    acquisition.  The coil impedance and the shunt
    $Z_\mathrm{sh} = Z_C \parallel R_\mathrm{load}$ form a voltage divider,
    $H(s) = V_C/V = Z_\mathrm{sh}/(Z_\mathrm{coil} + Z_\mathrm{sh})$.  That
    divider is :func:`vaft.formula.inductive_sensor.coil_rlc_transfer`, and
    it is the $H$ of :func:`inductive_coil_rlc_bode`.  The bottom row is the
    procedure: the field, what is measured -- a voltage, through the coil,
    the circuit, the integrator and the digitizer -- and what is inferred
    from it, the calibrated field or flux; under each stage is what can go
    wrong there.  The integration can equally be done numerically after
    digitizing the coil voltage.  A Rogowski coil or a flux loop is the same
    chain with a different coil geometry: a Rogowski coil links the current
    it encloses, which is not the plasma current alone when vessel or
    limiter currents pass through it.

    Parameters
    ----------
    labels : bool
        Draw the bands and the caveats under each stage.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds the stage ``nodes``, the chain ``edges``, the
        stage of each ``band``, where the illustration's ``sensor`` parts
        and the circuit's ``parts`` sit.

    References
    ----------
    The coil, its circuit and the caveats (polarity, finite size,
    self-resonance, cable pick-up, offset drift, calibration, vessel and
    eddy currents, Rogowski enclosed current) follow Hutchinson (2002),
    ch. 2, and Strait (2006); the divider in the Laplace variable follows
    Moret et al. (1998), Eqs. (3)-(4); sampling follows Oppenheim and
    Schafer (2010).  Full citations are in the module docstring, [1], [2],
    [4] and [5].
    """
    _check_labels(labels)
    items: List = []
    sensor = _sensor_illustration(items)
    (cx, cy), length, _, _ = _COIL
    x_arrow = cx + 0.5 * length + 1.45               # just past the field lines
    parts = _equivalent_circuit(items, x_arrow + 2.05, cy + 0.3)
    # the illustration and its circuit are one object: an "equivalent to" arrow between them
    items.append(Arrow((x_arrow, cy), (x_arrow + 1.0, cy), "->,black!55,line width=1.0pt", role="sensor:equivalent"))
    items.append(Label((x_arrow + 0.5, cy + 0.15), "\\begin{tabular}{c}equivalent\\\\circuit\\end{tabular}",
                       "small label,text=black!55,font=\\small", anchor="south", role="sensor:equivalent"))
    # the procedure under it
    nodes = [key for key, *_ in _STAGES]
    columns = {key: i * _STEP for i, key in enumerate(nodes)}
    boxes: Dict[str, Box] = {}
    bands = {key: band for key, _, _, band in _STAGES}
    if labels:
        spans = {"physics": ("field", "field"), "measured": ("coil", "digitizer"),
                 "inferred": ("observable", "observable")}
        for name, (a, b) in spans.items():
            x0, x1 = columns[a] - 0.5 * _STEP + 0.1, columns[b] + 0.5 * _STEP - 0.1
            items.append(Polyline.of([(x0, -2.75), (x1, -2.75), (x1, 1.55), (x0, 1.55)], BAND_STYLE,
                                     role=f"band:{name}", closed=True))
            items.append(Label((x0 + 0.15, 1.45), _BANDS[name], "concept band label", anchor="north west",
                               role=f"band:{name}"))
    for key, text, caveat, _ in _STAGES:
        style = "concept box" if bands[key] == "measured" else "concept leaf"
        boxes[key] = box(columns[key], 0.0, _BOX_W, _BOX_H, text, latex=True, role=f"node:{key}", style=style)
        items += list(boxes[key].items)
        if labels:
            items.append(Label((columns[key], -0.95), caveat, CAVEAT_STYLE, anchor="north", role=f"caveat:{key}"))
    edges = list(zip(nodes, nodes[1:]))
    for a, b in edges:
        start = (boxes[a].x + 0.5 * _BOX_W + 0.08, 0.0)
        end = (boxes[b].x - 0.5 * _BOX_W - 0.08, 0.0)
        items.append(Arrow(start, end, "connector", role=f"edge:{a}->{b}"))
    model = {"nodes": nodes, "edges": edges, "band": bands, "sensor": sensor, "parts": parts}
    return Diagram("inductive_sensor_chain", Scene(tuple(items)), model=model)


# ----------------------------------------------------------------------------- coil frequency response

#: damping ratios drawn on the Bode plot: ringing, lightly damped, flat, overdamped
BODE_DAMPING: Tuple[float, ...] = (0.05, 0.2, 1 / np.sqrt(2), 1.5)
#: what each damping ratio means physically, in the legend
BODE_REGIMES: Tuple[str, ...] = ("weak damping, strong resonance", "moderate resonance",
                                 "maximally flat, Butterworth", "overdamped")
_BODE_STYLES = ("chartblue,line width=1.5pt", "islandblue,line width=1.5pt", "black,line width=2.0pt",
                "driftred,line width=1.5pt,densely dashed")
_BODE_ZETA_TEXT = ("$0.05$", "$0.2$", "$1/\\sqrt{2}$", "$1.5$")
_LOG_F = (-2.0, 1.0)  # log10(f / f0) range
_STEP_T = (0.0, 6.0)  # t f0 range of the step response
_ENERGY_T = (0.0, 2.5)  # t f0 range of the energy panel
#: the energy panel's own curves: stored in L, stored in C
_ENERGY_STYLES = {"W_L": "orange!85!black,line width=1.2pt", "W_C": "teal!75!black,line width=1.2pt"}


def _normalized_coil_parameters(zeta: float) -> Tuple[float, float, float]:
    """(R, L, C) of a unit-f0 open-load coil of damping ``zeta``."""
    inductance, capacitance = 1.0, 1.0 / (2 * np.pi) ** 2   # omega0 = 2 pi: f0 = 1
    return 2.0 * zeta * np.sqrt(inductance / capacitance), inductance, capacitance


def _normalized_coil(zeta: float, x: np.ndarray) -> np.ndarray:
    """``coil_rlc_transfer`` on s = 2 pi i f for a unit-f0 open-load coil of damping ``zeta``."""
    return coil_rlc_transfer(2j * np.pi * x, *_normalized_coil_parameters(zeta))


def _stored_energy(zeta: float, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Energy left in L and C after a unit EMF step, over its initial value, for the unit-f0 coil.

    Relative to the final state the step leaves the capacitor charged by
    -1 V and the inductor without current: W_C = C (1 - y)^2 / 2 and
    W_L = L I^2 / 2 with I = C dy/dt (open load), both over C / 2.
    """
    r, ell, c = _normalized_coil_parameters(zeta)
    y = coil_rlc_step_response(t, r, ell, c)
    current = c * np.gradient(y, t, edge_order=2)
    w_c, w_l = (1.0 - y) ** 2, ell * current**2 / c
    return {"W_C": w_c, "W_L": w_l, "total": w_c + w_l}


def inductive_coil_rlc_bode(*, labels: bool = True) -> Diagram:
    r"""Gain, phase lag, step response and stored energy of a pick-up coil's RLC circuit, for four damping ratios.

    The coil and its cable form a second-order low-pass circuit: the divider
    $H = V_C/V$ of :func:`inductive_sensor_chain`.  For an open load its
    undamped natural frequency is $f_0 = 1/2\pi\sqrt{LC}$ and its damping
    ratio is $\zeta = (R/2)\sqrt{C/L}$.  A finite load $R_\mathrm{load}$
    raises $f_0$ to $\sqrt{(R + R_\mathrm{load})/(L C R_\mathrm{load})}/2\pi$,
    changes the damping (for a low-resistance coil it adds damping) and
    lowers the DC gain to
    $R_\mathrm{load}/(R + R_\mathrm{load})$.  It does not change the shape
    of the curves, which are drawn for the open load.  The four damping
    ratios are four physical regimes: weak damping with a strong resonance
    ($\zeta = 0.05$), a moderate resonance ($\zeta = 0.2$), the maximally
    flat Butterworth response ($\zeta = 1/\sqrt2$), and an overdamped circuit
    ($\zeta = 1.5$).  Well below $f_0$ the gain is 1 (0 dB) and the output is
    in phase with the EMF: the coil reads $-N\,\mathrm{d}\Phi/\mathrm{d}t$
    faithfully.  At $f_0$ the gain is $1/2\zeta$ and the output lags by
    $90^\circ$.  The peak itself sits slightly lower, at
    $f_\mathrm{peak} = f_0\sqrt{1 - 2\zeta^2}$ with height
    $1/(2\zeta\sqrt{1 - \zeta^2})$, and exists only for
    $\zeta < 1/\sqrt2$.  Above $f_0$ the signal is shunted away, falling
    40 dB per decade, and the lag tends to $180^\circ$.  The lag is the delay
    of the output behind the EMF, $-\arg H(i\omega)$, and is the same under
    either Fourier sign convention; VAFT's convention, ratified on #2385, is
    $e^{+i\omega t}$ with $H$ evaluated at $s = +i\omega$.

    The lower left panel shows the same circuits in time, driven by a unit
    step of the coil EMF.  An EMF step is a field ramp, not a field step: a
    field step would give an EMF impulse.  A weakly damped circuit
    overshoots and rings at $f_0\sqrt{1 - \zeta^2}$, the time-domain face of
    its Bode peak, inside an envelope $e^{-\zeta\omega_0 t}$, and then
    settles at the DC gain.  The Butterworth circuit overshoots by 4 % and
    settles within about one period.  The overdamped one never overshoots
    but rises more slowly.  The lower right panel shows why.  After the step
    the circuit holds energy relative to its final state, with every
    $\Delta$ counted from the final value: $W_C = \frac12 C\,\Delta V_C^2$
    in the capacitor and $W_L = \frac12 L\,\Delta I^2$ in the inductor.  The
    circuit swaps that energy between them every half period, and only the
    resistances remove it, at the rate
    $P = \Delta I^2 R + \Delta V_C^2/R_\mathrm{load}$; the second term
    vanishes for the open load drawn.  With weak damping each swap loses little, so the
    energy sloshes back and forth many times: that is the ringing.  Driven
    near $f_0$, the same small loss per cycle lets the response build up
    into the resonant peak.  With strong damping the resistance takes the
    energy before the inductor can hand it back, and nothing oscillates.

    Parameters
    ----------
    labels : bool
        Draw region labels, the curve legend and the notes.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds the gain, lag, step and energy charts
        (``"gain"``, ``"lag"``, ``"step"``, ``"energy"``), each a
        :class:`Chart` in data coordinates (``gain.points`` holds the
        resonant peaks), the damping ratios and the name of each regime.

    References
    ----------
    The coil-and-cable equivalent circuit and its resonance follow
    Hutchinson (2002), ch. 2, Strait (2006) and Moret et al. (1998), whose
    Eqs. (3)-(4) write the probe transfer in the Laplace variable; the
    resonant peak and the step response of a second-order system follow
    Ogata (2010).  Full citations are in the module docstring, [1], [2],
    [4] and [6].
    """
    _check_labels(labels)
    x = np.logspace(*_LOG_F, 601)
    lx = np.log10(x)
    gain = Chart(x_range=_LOG_F, y_range=(-40.0, 30.0))
    lag = Chart(x_range=_LOG_F, y_range=(0.0, 205.0))
    step = Chart(x_range=_STEP_T, y_range=(0.0, 2.1))
    energy = Chart(x_range=_ENERGY_T, y_range=(0.0, 1.25))
    styles: Dict[str, str] = {}
    t = np.linspace(*_STEP_T, 1201)
    peaks: Dict[str, Tuple[float, float]] = {}
    for zeta, style in zip(BODE_DAMPING, _BODE_STYLES):
        h = _normalized_coil(zeta, x)
        key = f"zeta={zeta:.3g}"
        gain.curves[key] = np.round(np.c_[lx, 20 * np.log10(np.abs(h))], 9)
        # the output's delay behind the EMF as an angle: the same under either Fourier sign
        lag.curves[key] = np.round(np.c_[lx, -np.degrees(np.unwrap(np.angle(h)))], 9)
        # the same circuit driven by a unit step of its EMF (not of the field)
        step.curves[key] = np.round(np.c_[t, coil_rlc_step_response(t, *_normalized_coil_parameters(zeta))], 9)
        styles[key] = style
        f_peak, peak = coil_rlc_peak(*_normalized_coil_parameters(zeta))
        if f_peak > 0:
            peaks[key] = (float(np.log10(f_peak)), float(20 * np.log10(peak)))
    for chart in (gain, lag):
        chart.curves["f0"] = np.array([[0.0, chart.y_range[0]], [0.0, chart.y_range[1]]])
    step.curves["dc"] = np.array([[_STEP_T[0], 1.0], [_STEP_T[1], 1.0]])
    gain.points.update(peaks)
    # energy: a lightly damped circuit swaps it between L and C; a heavily damped one loses it at once
    te = np.linspace(*_ENERGY_T, 1201)
    light, heavy = _stored_energy(BODE_DAMPING[0], te), _stored_energy(BODE_DAMPING[3], te)
    energy.curves["W_C"] = np.round(np.c_[te, light["W_C"]], 9)
    energy.curves["W_L"] = np.round(np.c_[te, light["W_L"]], 9)
    energy.curves["total"] = np.round(np.c_[te, light["total"]], 9)
    energy.curves["total_overdamped"] = np.round(np.c_[te, heavy["total"]], 9)

    gain.labels.update({"flat": (-1.1, 6.0), "peak": (-0.95, 21.0), "shunt": (0.78, -8.0)})
    lag.labels.update({"lag_low": (-1.35, 42.0), "lag_high": (0.62, 195.0)})
    step.labels.update({"overshoot": (1.3, 1.95), "ring": (3.9, 1.72), "over": (4.0, 0.3)})
    energy.labels.update({"W_C": (0.4, 1.17), "W_L": (1.3, 1.17), "total": (1.85, 0.66), "heavy": (1.6, 0.95)})
    x_ticks = [-2.0, -1.0, 0.0, 1.0]
    x_text = ["$10^{-2}$", "$10^{-1}$", "$1$", "$10$"]
    guide = "black!45,densely dotted,line width=0.9pt"
    gain_scene = render_chart(
        gain, x_label="$f / f_0$", y_label="gain $|H|$ [dB]",
        curve_styles={"f0": guide, **styles},
        region_text={"flat": "reads the EMF",
                     "peak": "\\begin{tabular}{c}peak at\\\\$f_\\mathrm{peak} = f_0\\sqrt{1 - 2\\zeta^2}$\\end{tabular}",
                     "shunt": "shunted"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("flat", "peak", "shunt")},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=[-40.0, -20.0, 0.0, 20.0])
    gain_scene = gain_scene + Scene(tuple(Marker(tuple(map(float, gain.to_cm(xy))), "o", "black", role="f_peak")
                                          for xy in peaks.values()))
    lag_scene = render_chart(
        lag, x_label="$f / f_0$", y_label="phase lag [deg]",
        curve_styles={"f0": guide, **styles},
        region_text={"lag_low": "in phase well below $f_0$", "lag_high": "lag $\\to 180^\\circ$ above $f_0$"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("lag_low", "lag_high")},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=[0.0, 90.0, 180.0])
    step_scene = render_chart(
        step, x_label="$t\\,f_0$", y_label="$V_C$ per volt of EMF step",
        curve_styles={"dc": guide, **styles},
        region_text={"overshoot": "overshoot",
                     "ring": "\\begin{tabular}{c}rings at $f_0\\sqrt{1-\\zeta^2}$, decays as $e^{-\\zeta\\omega_0 t}$,"
                             "\\\\settles at the DC gain\\end{tabular}",
                     "over": "overdamped: no overshoot, slower rise"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("overshoot", "ring", "over")},
        x_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], y_ticks=[0.0, 1.0, 2.0])
    energy_scene = render_chart(
        energy, x_label="$t\\,f_0$", y_label="stored energy / initial",
        curve_styles={**_ENERGY_STYLES, "total": styles["zeta=0.05"] + ",line width=2.2pt",
                      "total_overdamped": styles["zeta=1.5"]},
        region_text={"W_C": "$W_C = \\tfrac12 C\\,\\Delta V_C^2$", "W_L": "$W_L = \\tfrac12 L\\,\\Delta I^2$",
                     "total": "\\begin{tabular}{l}total, $\\zeta = 0.05$: drained by\\\\"
                              "$P = \\Delta I^2 R + \\Delta V_C^2/R_\\mathrm{load}$\\end{tabular}",
                     "heavy": "total, $\\zeta = 1.5$: mostly gone within one period"} if labels else {},
        region_styles={"W_C": REGION_STYLE + ",text=teal!75!black", "W_L": REGION_STYLE + ",text=orange!85!black",
                       "total": REGION_STYLE + ",text=chartblue", "heavy": REGION_STYLE + ",text=driftred"},
        x_ticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], y_ticks=[0.0, 0.5, 1.0])
    gap = CHART_WIDTH + 3.2
    drop = -(CHART_HEIGHT + 5.4)
    scene = _axis_titles(gain_scene + lag_scene.transformed(offset=(gap, 0.0))
                         + step_scene.transformed(offset=(0.0, drop))
                         + energy_scene.transformed(offset=(gap, drop)))
    items: List = list(scene.items)
    if labels:
        # one legend shared by the gain, lag and step panels: what each damping ratio means
        names = [f"{regime} ($\\zeta = {z.strip('$')}$)" for regime, z in zip(BODE_REGIMES, _BODE_ZETA_TEXT)]
        entries = list(zip(_BODE_STYLES, names))
        centre = 0.5 * (2 * CHART_WIDTH + 3.2)
        _legend_row(items, entries[:2], centre, -1.9, 9.6)
        _legend_row(items, entries[2:], centre, -2.6, 9.6)
        items.append(Label((0.0, CHART_HEIGHT + 1.0),
                           "$H = V_C/V$: coil output over its EMF;\\quad $f_0 = 1/2\\pi\\sqrt{LC}$;\\quad "
                           "$\\zeta = \\tfrac{R}{2}\\sqrt{C/L}$ (open load: $R_\\mathrm{load} \\to \\infty$)",
                           "small label,text=black!70", anchor="south west", role="note"))
        items.append(Label((0.0, drop + CHART_HEIGHT + 1.0),
                           "After a unit step of the coil EMF (a field ramp, not a field step)",
                           "small label,text=black!70", anchor="south west", role="note"))
        items.append(Label((gap, drop + CHART_HEIGHT + 1.0),
                           "Energy after the step ($\\Delta$: from the final value): swapped $L \\leftrightarrow C$, drained by $R$",
                           "small label,text=black!70", anchor="south west", role="note"))
    model = {"gain": gain, "lag": lag, "step": step, "energy": energy, "damping": BODE_DAMPING,
             "regimes": BODE_REGIMES}
    return Diagram("inductive_coil_rlc_bode", Scene(tuple(items)), model=model)


# ----------------------------------------------------------------------------- integrators

#: the integrators compared: (key, legend text, style)
_INTEGRATORS = (
    ("ideal", "ideal integrator", "black,line width=1.5pt,dash pattern=on 0.1pt off 2.4pt"),
    ("leaky", "leaky, $\\tau = 10$ ms", "chartblue,line width=1.8pt"),
    ("passive", "passive, $\\tau = RC = 1$ ms", "islandblue,line width=1.6pt,densely dashed"),
    ("digital", "trapezoid, $f_s = 1$ MHz", "driftred,line width=1.8pt"),
)
#: parameters of the comparison [s, s, s, Hz]
INTEGRATOR_PARAMETERS = {"tau_int": 1e-3, "tau_leak": 1e-2, "rc": 1e-3, "sample_rate": 1e6}


#: the leak resistor, the one element the leaky integrator adds
_LEAK_STYLE = "driftred,line width=1.4pt"
#: panel titles: a bold letter and what the panel shows
_PANEL_STYLE = "small label,text=black!75"


def _integrator_circuit(items: List, x0: float, y: float, *, leaky: bool) -> Dict[str, Tuple[float, float]]:
    """An inverting integrator from its input terminal at (``x0``, ``y``); ``leaky`` adds R_leak across C_i."""
    amp = cc.opamp((x0 + 1.95, y - 0.3), width=1.05, height=1.2)
    minus, plus, out = amp.terminals["minus"], amp.terminals["plus"], amp.terminals["out"]
    node = minus[0] - 0.35
    items.append(Marker((x0, y), "o", "black", role="circuit"))
    items.append(Label((x0 - 0.12, y), "$V$", "small label", anchor="east", role="circuit:Vin"))
    items += cc.resistor((x0, y), (node, y), body=0.6, amplitude=0.11)
    items.append(Label((0.5 * (x0 + node), y - 0.2), "$R_i$", "small label", anchor="north", role="circuit:Ri"))
    items.append(cc.wire([(node, y), minus]))
    items.append(cc.junction((node, y)))
    items += list(amp.items)
    xg = plus[0] - 0.45
    items.append(cc.wire([plus, (xg, plus[1]), (xg, plus[1] - 0.3)]))
    items += cc.ground((xg, plus[1] - 0.3), width=0.4)
    top = y + 0.85
    xo = out[0] + 0.3
    items.append(cc.wire([(node, y), (node, top)]))
    items += cc.capacitor((node, top), (xo, top), gap=0.14, plate_length=0.45)
    items.append(Label((0.5 * (node + xo), top + 0.25), "$C_i$", "small label", anchor="south", role="circuit:Ci"))
    items.append(cc.wire([out, (xo, out[1]), (xo, top)]))
    items.append(cc.junction((xo, out[1])))
    if leaky:
        leak = y + 1.75
        items.append(cc.wire([(node, top), (node, leak)], style=_LEAK_STYLE))
        items += cc.resistor((node, leak), (xo, leak), body=0.6, amplitude=0.11, style=_LEAK_STYLE)
        items.append(cc.wire([(xo, top), (xo, leak)], style=_LEAK_STYLE))
        items.append(Label((0.5 * (node + xo), leak + 0.2), "$R_\\mathrm{leak}$: a discharge path for the charge on $C_i$",
                           "small label,text=driftred", anchor="south", role="circuit:Rleak"))
        items.append(cc.junction((node, top)))
        items.append(cc.junction((xo, top)))
    xt = xo + 0.7
    items.append(cc.wire([(xo, out[1]), (xt, out[1])]))
    items.append(Marker((xt, out[1]), "o", "black", role="circuit"))
    items.append(Label((xt + 0.12, out[1]), "$V_\\mathrm{out}$", "small label", anchor="west", role="circuit:Vout"))
    return {"in": (x0, y), "out": (xt, out[1]), "node": (node, y)}


def _drift_origin(items: List, x0: float, y0: float, labels: bool) -> Dict[str, np.ndarray]:
    """Three strips on one time axis: a constant field, a coil voltage that is only an offset, the drifting rebuild.

    The reconstruction is $B_\\mathrm{rec}(t) = B(0) - (1/NA)\\int_0^t V\\,dt'$, from $V = -NA\\,dB/dt$ and
    $B_\\mathrm{rec}(0) = B(0)$; with $V = V_\\mathrm{off} > 0$ and no physical EMF it falls linearly.
    """
    width, t_star = 8.0, 6.0                          # time axis length and the marked instant [cm]
    t = np.linspace(0.0, 1.0, 201)                     # t / T
    b0, v_off, na = 1.0, 0.6, 1.0                      # field, offset and NA in display units
    error = -integrator_offset_drift(t, v_off, na)     # -(1/NA) * integral of V_off: the ideal integrator's ramp
    rows = {"B": y0 + 5.0, "V": y0 + 2.75, "rec": y0 + 0.0}
    scale = {"B": 0.9, "V": 1.2, "rec": 1.2}
    xs = x0 + width * t
    curves = {"B": np.c_[t, np.full_like(t, b0)], "V": np.c_[t, np.full_like(t, v_off)], "rec": np.c_[t, b0 + error]}
    names = {"B": "$B$", "V": "$V$", "rec": "$B_\\mathrm{rec}$"}
    for key, base in rows.items():
        axis_style = "chart axis" if key == "rec" else "black!45,line width=0.6pt"
        end = (x0 + width + 0.4, base)
        items.append(Arrow((x0, base), end, axis_style, role="origin:axis") if key == "rec"
                     else Polyline.of([(x0, base), end], axis_style, role="origin:axis"))
        items.append(Polyline.of([(x0, base), (x0, base + 1.45)], "black!45,line width=0.6pt", role="origin:axis"))
        items.append(Label((x0 - 0.15, base + 0.75), names[key], "small label", anchor="east", role="origin:axis"))
    # the offset's accumulated area up to t*, and the same instant on the rebuilt field
    vb, vs = rows["V"], scale["V"]
    area = [(x0, vb), (x0, vb + vs * v_off), (x0 + t_star, vb + vs * v_off), (x0 + t_star, vb)]
    items.append(Polyline.of(area, "fill=driftred!22,draw=none", role="origin:area", closed=True))
    items.append(Polyline.of([(x0, rows["B"] + scale["B"] * b0), (x0 + width, rows["B"] + scale["B"] * b0)],
                             "black,line width=1.6pt", role="origin:B"))
    items.append(Polyline.of([(x0, vb + vs * v_off), (x0 + width, vb + vs * v_off)], "driftred,line width=1.6pt",
                             role="origin:V"))
    rb, rs = rows["rec"], scale["rec"]
    items.append(Polyline.of([(x0, rb + rs * b0), (x0 + width, rb + rs * b0)], "black!45,dashed,line width=0.8pt",
                             role="origin:true"))
    items.append(Polyline.of(np.c_[xs, rb + rs * curves["rec"][:, 1]], "chartblue,line width=1.8pt", role="origin:rec"))
    items.append(Polyline.of([(x0 + t_star, vb + vs * v_off + 0.15), (x0 + t_star, rb)],
                             "black!40,densely dotted,line width=0.7pt", role="origin:instant"))
    e_star = float(np.interp(t_star / width, t, error))
    y_true, y_rec = rb + rs * b0, rb + rs * (b0 + e_star)
    items.append(Arrow((x0 + t_star + 0.2, y_true), (x0 + t_star + 0.2, y_rec), "<->,black,line width=0.8pt",
                       role="origin:error"))
    if labels:
        items.append(Label((x0 + 0.2, rows["B"] + scale["B"] * b0 + 0.12), "true field: constant, no EMF",
                           "small label", anchor="south west", role="origin:note"))
        items.append(Label((x0 + 0.2, vb + vs * v_off + 0.12), "coil voltage: only an offset $V_\\mathrm{off}$",
                           "small label,text=driftred", anchor="south west", role="origin:note"))
        items.append(Label((x0 + 0.5 * t_star, vb + 0.5 * vs * v_off), "$\\int_0^t V_\\mathrm{off}\\,dt'$",
                           "small label", anchor="center", role="origin:note"))
        items.append(Label((x0 + 0.2, y_true + 0.12), "true $B$", "small label,text=black!60", anchor="south west",
                           role="origin:note"))
        items.append(Label((x0 + t_star + 0.35, 0.5 * (y_true + y_rec)), "$\\Delta B_\\mathrm{error}$", "small label",
                           anchor="west", role="origin:note"))
        items.append(Label((x0 + 0.62 * width, rb - 0.2), "time $t$", "xlabel,font=\\large", anchor="north",
                           role="origin:axis"))
        items.append(Label((x0, rb - 0.95),
                           "$\\Delta B_\\mathrm{error}(t) = -\\dfrac{1}{NA}\\int_0^t V_\\mathrm{off}\\,dt' = "
                           "-\\dfrac{V_\\mathrm{off}}{NA}\\,t$", "small label", anchor="north west", role="origin:note"))
        items.append(Label((x0, rb - 2.1),
                           "\\begin{tabular}{l}rebuilt as $B_\\mathrm{rec} = B(0) - \\tfrac{1}{NA}\\int_0^t V\\,dt'$, "
                           "from $V = -NA\\,\\mathrm{d}B/\\mathrm{d}t$;\\\\"
                           "starts at $B_\\mathrm{rec}(0) = B(0)$; $V_\\mathrm{off} > 0$ makes it fall\\end{tabular}",
                           "small label,text=black!60", anchor="north west", role="origin:note"))
    return {key: np.round(curve, 9) for key, curve in curves.items()}


def integrator_response_and_drift(*, labels: bool = True) -> Diagram:
    r"""Ideal and leaky integrators: their circuits, where drift comes from, their gain, and the drift itself.

    An inductive sensor measures $\mathrm{d}\Phi/\mathrm{d}t$, so its
    signal must be integrated to give the flux or field.  Panel A shows the
    two analog integrators.  The ideal inverting integrator feeds its output
    back through a capacitor $C_i$, which the input current $V/R_i$
    charges, so $H_\mathrm{ideal}(s) = -1/(R_iC_i s)$.  The leaky one adds a
    resistor $R_\mathrm{leak}$ across $C_i$: a discharge path through which
    the accumulated charge drains with the time constant
    $\tau = R_\mathrm{leak}C_i$, giving
    $H_\mathrm{leaky}(s) = -1/[R_iC_i(s + 1/\tau)]$.  Panel B shows where
    drift comes from.  The field is constant, so the coil has no EMF, but
    the voltage the integrator sees still carries a small offset
    $V_\mathrm{off}$, an amplifier offset or a digitizer bias.  The field is
    rebuilt as $B_\mathrm{rec} = B(0) - (1/NA)\int_0^t V\,dt'$, which
    follows from $V = -NA\,\mathrm{d}B/\mathrm{d}t$ and starts at
    $B_\mathrm{rec}(0) = B(0)$.  That integral takes in the offset as well:
    the shaded area becomes the error
    $\Delta B_\mathrm{error}(t) = -(1/NA)\int_0^t V_\mathrm{off}\,dt'
    = -V_\mathrm{off}t/NA$.  The rebuilt field drifts although the real one
    never changed.

    Panel C shows, for a sinusoid, the gain of each integrator divided by
    the gain of an ideal one.  For the leaky integrator that ratio is
    $G_\mathrm{leaky,rel} = i\omega\tau/(1 + i\omega\tau)$.  The integrator
    on its own is a low-pass, but the field it rebuilds, compared with an
    ideal integration, is high-passed above $f_c = 1/2\pi\tau$: slower field
    is lost.  The leaky integrator is drawn with $\tau = 10$ ms; a passive
    RC integrator ($\tau = RC = 1$ ms) behaves the same way.  A trapezoidal
    digital integrator ($f_s = 1$ MHz) has no such corner and no phase
    error, but its gain falls towards the Nyquist frequency $f_s/2$, beyond
    which a sampled signal does not exist; the analog curves continue past
    it.  In the middle band all four agree.  Panel D shows the offset's
    effect over time, from a zero initial output.  Through the ideal
    integrator $V_\mathrm{ideal}(t) = -V_\mathrm{off}t/R_iC_i$ grows without
    bound; through the leaky one
    $V_\mathrm{leaky}(t) = -(V_\mathrm{off}\tau/R_iC_i)(1 - e^{-t/\tau})$
    levels off.  Both outputs are negative, so the panel plots their
    magnitude, normalized to the leaky level.  A passive RC integrator
    drifts like the leaky one and a trapezoidal digital integrator like the
    ideal one.  The leak bounds the drift at a price: it forgets real flux
    as well, so the rebuilt response to a field step that is then held
    decays as $e^{-t/\tau}$.  That is the trade-off every long-pulse
    magnetic diagnostic has to settle.

    Parameters
    ----------
    labels : bool
        Draw region labels, the legend and the notes.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds ``"response"`` (gain over the ideal
        integrator's against $\log_{10} f$) and ``"drift"`` (output
        magnitude over the leaky level-off value against $t/\tau$) charts,
        the ``"origin"`` curves of panel B (field, coil voltage and rebuilt
        field against $t/T$), the ``"circuits"`` terminals and the
        parameters.

    References
    ----------
    The passive and active integrators follow Hutchinson (2002), ch. 2, and
    Strait et al. (2008), Eqs. (8)-(9); offset drift in practice, Strait
    (2006); the trapezoidal integrator, Oppenheim and Schafer (2010).  Full
    citations are in the module docstring, [1], [2], [3] and [5].
    """
    _check_labels(labels)
    p = INTEGRATOR_PARAMETERS
    f = np.logspace(0.0, 6.0, 801)                  # analog integrators: the whole band
    f_digital = np.logspace(0.0, np.log10(0.49 * p["sample_rate"]), 801)   # a sampled one stops at f_s/2
    s = 2j * np.pi * f
    ideal = integrator_transfer(s, p["tau_int"])
    ratio = {
        "ideal": np.ones_like(f),
        "leaky": np.abs(integrator_transfer(s, p["tau_int"], p["tau_leak"]) / ideal),
        "passive": np.abs(integrator_transfer(s, p["rc"], p["rc"]) / integrator_transfer(s, p["rc"])),
        "digital": trapezoid_integrator_gain_ratio(f_digital, p["sample_rate"]),
    }
    response = Chart(x_range=(0.0, 6.0), y_range=(0.0, 1.35))
    for key, *_ in _INTEGRATORS:
        grid = f_digital if key == "digital" else f
        response.curves[key] = np.round(np.c_[np.log10(grid), ratio[key]], 9)
    nyquist = np.log10(0.5 * p["sample_rate"])
    response.curves["nyquist"] = np.array([[nyquist, 0.0], [nyquist, 1.35]])
    # the two analog corners f_c = 1/(2 pi tau): where the leaky and the passive integrator fall to 1/sqrt2
    corners = {"leaky": np.log10(1 / (2 * np.pi * p["tau_leak"])), "passive": np.log10(1 / (2 * np.pi * p["rc"]))}
    response.labels.update({"slow": (2.0, 1.24), "plateau": (3.7, 0.9), "nyq": (nyquist - 0.4, 1.24),
                            "highpass": (3.8, 0.5), "digital": (4.2, 0.15)})
    response_scene = render_chart(
        response, x_label="frequency $f$ [Hz]", y_label="gain / ideal gain",
        curve_styles={"nyquist": "black!45,densely dotted,line width=0.9pt",
                      **{key: style for key, _, style in _INTEGRATORS[1:]}, "ideal": _INTEGRATORS[0][2]},
        region_text={"slow": "slow field lost below each corner $f_c$", "plateau": "all four $\\approx 1$ here",
                     "nyq": "$f_s/2$",
                     "highpass": "\\begin{tabular}{c}leaky over ideal:\\\\$G_\\mathrm{leaky,rel} = "
                                 "\\dfrac{i\\omega\\tau}{1 + i\\omega\\tau}$, $f_c = \\dfrac{1}{2\\pi\\tau}$\\\\"
                                 "a high-pass on the field\\end{tabular}",
                     "digital": "digital error near $f_s/2$"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("slow", "plateau", "nyq", "highpass", "digital")},
        x_ticks=[0.0, 2.0, 4.0, 6.0], x_tick_text=["$1$", "$10^2$", "$10^4$", "$10^6$"],
        y_ticks=[0.0, 0.5, 1.0])
    if labels:  # one leader from the label down to each analog corner
        leaders = []
        for key, xc in corners.items():
            tail, tip = response.to_cm([xc, 1.16]), response.to_cm([xc, 2 ** -0.5 + 0.04])
            leaders.append(Arrow(tuple(map(float, tail)), tuple(map(float, tip)), "->,black!60,line width=0.7pt",
                                 role=f"region_slow:{key}"))
        response_scene = response_scene + Scene(tuple(leaders))
    # drift of a constant offset: magnitude over the leaky integrator's level-off value (the outputs are negative)
    t = np.linspace(0.0, 5.0, 501)                    # t / tau_leak
    tau_leak, tau_int = p["tau_leak"], p["tau_int"]
    level = tau_leak / tau_int
    drift = Chart(x_range=(0.0, 5.0), y_range=(0.0, 3.0))
    drift.curves["ideal"] = np.round(np.c_[t, integrator_offset_drift(t * tau_leak, 1.0, tau_int) / level], 9)
    drift.curves["leaky"] = np.round(np.c_[t, integrator_offset_drift(t * tau_leak, 1.0, tau_int, tau_leak) / level], 9)
    drift.curves["level"] = np.array([[0.0, 1.0], [5.0, 1.0]])
    drift.labels.update({"ramp": (1.2, 2.55), "sat": (3.75, 1.55), "forget": (3.4, 0.45)})
    drift_scene = render_chart(
        drift, x_label="$t / \\tau$",
        y_label="$|V_\\mathrm{out}|\\,R_iC_i / (V_\\mathrm{off}\\,\\tau)$",
        curve_styles={"level": "black!35,dashed,line width=0.6pt",
                      "ideal": _INTEGRATORS[0][2],
                      "leaky": _INTEGRATORS[1][2]},
        region_text={"ramp": "\\begin{tabular}{c}ideal: unbounded\\\\"
                             "$V_\\mathrm{ideal} = -\\dfrac{V_\\mathrm{off}}{R_iC_i}\\,t$\\end{tabular}",
                     "sat": "\\begin{tabular}{c}leaky: bounded\\\\"
                            "$V_\\mathrm{leaky} = -\\dfrac{V_\\mathrm{off}\\,\\tau}{R_iC_i}\\left(1 - e^{-t/\\tau}\\right)$"
                            "\\end{tabular}",
                     "forget": "\\begin{tabular}{c}the leak forgets real flux too:\\\\"
                               "a held field step decays as $e^{-t/\\tau}$\\end{tabular}"} if labels else {},
        region_styles={"ramp": REGION_STYLE, "sat": REGION_STYLE, "forget": REGION_STYLE + ",text=black!70"},
        x_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], y_ticks=[0.0, 1.0, 2.0, 3.0])
    # the top row: the two circuits (A) and where drift comes from (B)
    gap = CHART_WIDTH + 3.4
    drop = -(CHART_HEIGHT + 5.6)
    circuits: List = []
    ideal_parts = _integrator_circuit(circuits, 0.4, 4.6, leaky=False)
    leaky_parts = _integrator_circuit(circuits, 0.4, 0.7, leaky=True)
    circuits.append(Label((5.9, 4.3), "$H_\\mathrm{ideal}(s) = -\\dfrac{1}{R_iC_i\\,s}$", "small label",
                          anchor="west", role="circuit:H"))
    circuits.append(Label((5.9, 0.4), "\\begin{tabular}{l}$H_\\mathrm{leaky}(s) = -\\dfrac{1}{R_iC_i\\,(s + 1/\\tau)}$"
                          "\\\\[2pt]$\\tau = R_\\mathrm{leak}C_i$\\end{tabular}", "small label", anchor="west",
                          role="circuit:H"))
    origin: List = []
    origin_curves = _drift_origin(origin, gap, -0.6, labels)
    items: List = list(_axis_titles(Scene(tuple(circuits)) + Scene(tuple(origin))
                                    + response_scene.transformed(offset=(0.0, drop))
                                    + drift_scene.transformed(offset=(gap, drop))).items)
    titles = (((0.0, CHART_HEIGHT + 1.0), "\\textbf{A}\\quad Ideal and leaky inverting integrators"),
              ((gap, CHART_HEIGHT + 1.0), "\\textbf{B}\\quad A constant field, an offset, a drifting rebuild"),
              ((0.0, drop + CHART_HEIGHT + 1.0), "\\textbf{C}\\quad Gain relative to an ideal integrator, for a sinusoid"),
              ((gap, drop + CHART_HEIGHT + 1.0), "\\textbf{D}\\quad A constant input offset from $t = 0$, zero initial output"))
    for at, text in titles:
        items.append(Label(at, text, _PANEL_STYLE, anchor="south west", role="title"))
    if labels:
        # each chart's own legend: C compares all four, D only drifts an ideal and a leaky one
        entries = [(style, name) for _, name, style in _INTEGRATORS]
        _legend_row(items, entries[:2], 0.5 * CHART_WIDTH, drop - 1.9, 5.2)
        _legend_row(items, entries[2:], 0.5 * CHART_WIDTH, drop - 2.55, 5.2)
        # tau only scales the normalized drift axes, so the right legend does not quote it
        _legend_row(items, [entries[0], (entries[1][0], "leaky integrator")], gap + 0.5 * CHART_WIDTH, drop - 1.9, 4.6)
        items.append(Label((gap + 0.5 * CHART_WIDTH, drop - 2.55),
                           "passive RC drifts like the leaky one, trapezoid like the ideal one",
                           "small label,text=black!70", anchor="center", role="legend:note"))
    model = {"response": response, "drift": drift, "origin": origin_curves, "parameters": dict(p),
             "circuits": {"ideal": ideal_parts, "leaky": leaky_parts}}
    return Diagram("integrator_response_and_drift", Scene(tuple(items)), model=model)


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = (
    "inductive_coil_rlc_bode",
    "inductive_sensor_chain",
    "integrator_response_and_drift",
)

#: The committed reference SVGs this module's builders draw: asset file name -> (builder, keyword
#: arguments). :data:`vaft.diagram.build.CANONICAL` collects them.
CANONICAL_ASSETS = {
    "inductive_sensor_chain.svg": ("inductive_sensor_chain", {}),
    "inductive_coil_rlc_bode.svg": ("inductive_coil_rlc_bode", {}),
    "integrator_response_and_drift.svg": ("integrator_response_and_drift", {}),
}
