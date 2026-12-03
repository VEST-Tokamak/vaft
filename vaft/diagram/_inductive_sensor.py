"""Inductive magnetic sensors: the measurement chain, the coil's frequency response and the integrator.

Three figures for the shared base of every inductive diagnostic (#2385):

* :func:`inductive_sensor_chain` -- field at the coil, pick-up coil, coil
  and cable circuit, integrator, calibrated observable, with the circuit
  drawn underneath and what each stage can get wrong.  It separates what is
  measured (a voltage) from what is inferred (a field, flux or current).
* :func:`inductive_coil_rlc_bode` -- the gain and phase lag of the coil
  circuit against frequency for several damping ratios, computed by
  :func:`vaft.formula.inductive_sensor.coil_rlc_transfer`.
* :func:`integrator_response_and_drift` -- how much of an ideal integration
  a leaky analog, a passive RC and a trapezoidal digital integrator deliver,
  and how a constant offset drifts through an ideal and a leaky one.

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
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from vaft.formula.inductive_sensor import (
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
_COIL = ((3.2, 4.75), 3.0, 1.2, 6)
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


def _equivalent_circuit(items: List, x0: float, y: float) -> Dict[str, Tuple[float, float]]:
    """The coil's equivalent circuit from ``x0`` along ``y``: EMF with L and R, cable C, integrator, digitizer."""
    g = y - 1.6                                        # ground rail height
    parts: Dict[str, Tuple[float, float]] = {}
    xs = x0 + 0.6                                      # the EMF source, + at the top
    items += cc.emf_source((xs, y), (xs, g))
    items.append(Label((xs - 0.4, 0.5 * (y + g)), "$V$", "small label", anchor="east", role="circuit:V"))
    items += cc.inductor((xs, y), (xs + 1.3, y), body=0.8)
    items.append(Label((xs + 0.65, y + 0.3), "$L$", "small label", anchor="south", role="circuit:L"))
    items += cc.resistor((xs + 1.3, y), (xs + 2.6, y), body=0.8)
    items.append(Label((xs + 1.95, y + 0.25), "$R$", "small label", anchor="south", role="circuit:R"))
    # the coil itself: EMF, L and R inside one dashed outline
    items.append(Polyline.of([(xs - 0.85, g + 0.35), (xs + 2.75, g + 0.35), (xs + 2.75, y + 0.95),
                              (xs - 0.85, y + 0.95)], "black!45,densely dashed,line width=0.7pt",
                             role="circuit:coil_outline", closed=True))
    items.append(Label((xs + 1.0, g + 0.45), "coil", "small label,text=black!60", anchor="south",
                       role="circuit:coil_outline"))
    parts["coil"] = (xs + 1.3, y)
    xcap = xs + 3.5                                     # cable capacitance to the rail
    items.append(cc.wire([(xs + 2.6, y), (xcap + 0.9, y)]))
    items.append(cc.junction((xcap, y)))
    items += cc.capacitor((xcap, y), (xcap, g))
    items.append(Label((xcap + 0.35, 0.5 * (y + g)), "$C$", "small label", anchor="west", role="circuit:C"))
    parts["shunt"] = (xcap, y)
    # an inverting integrator: its input resistor is the coil's load (the inverting input is a virtual ground)
    amp = cc.opamp((xcap + 2.75, y - 0.3), width=1.05, height=1.2)
    minus, plus, out = amp.terminals["minus"], amp.terminals["plus"], amp.terminals["out"]
    node = minus[0] - 0.35
    items += cc.resistor((xcap + 0.9, y), (node, y), body=0.6, amplitude=0.11)
    items.append(Label((0.5 * (xcap + 0.9 + node), y - 0.2), "$R_i = R_L$", "small label", anchor="north",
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
    items.append(Label((0.5 * (node + xo), leak + 0.2), "leak $R_f$", "small label,text=black!60",
                       anchor="south", role="circuit:Rf"))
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
    items += cc.ground((0.5 * (xcap + plus[0] - 0.2), g), lead=0.25)
    items.append(cc.junction((0.5 * (xcap + plus[0] - 0.2), g)))
    return parts


def inductive_sensor_chain(*, labels: bool = True) -> Diagram:
    r"""The pick-up coil, its equivalent circuit, and the chain from field to calibrated observable.

    The top row is the sensor itself: a coil of $N$ turns, each of area $A$,
    threaded by the field component $B_n$ normal to its turns.  The coil
    links the flux $\Phi = N A B_n$, and Faraday's law puts the voltage
    $V = -\mathrm{d}\Phi/\mathrm{d}t$ across its two terminals, the $+$
    terminal fixed by the winding sense.  Beside it is the coil's equivalent
    circuit: that voltage as a source in series with the coil's own
    inductance $L$ and resistance $R$, the cable's shunt capacitance $C$,
    an inverting integrator whose input resistor $R_i$ is the load the coil
    sees (its inverting input is a virtual ground, so $R_i$ plays the role
    of $R_L$ in :func:`vaft.formula.inductive_sensor.coil_rlc_transfer`),
    an optional leak resistor $R_f$, and the digitizer.  The bottom row is
    the procedure: the field, what is measured -- a voltage, through the
    coil, the circuit, the integrator and the digitizer -- and what is
    inferred from it, the calibrated field or flux; under each stage is
    what can go wrong there.  The integration can equally be done
    numerically after digitizing the coil voltage.  A Rogowski coil or a
    flux loop is the same chain with a different coil geometry: a Rogowski
    coil links the current it encloses, which is not the plasma current
    alone when vessel or limiter currents pass through it.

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
    ch. 2, and Strait (2006); sampling follows Oppenheim and Schafer
    (2010).  Full citations are in the module docstring, [1], [2] and [5].
    """
    _check_labels(labels)
    items: List = []
    sensor = _sensor_illustration(items)
    (cx, cy), length, _, _ = _COIL
    x_arrow = cx + 0.5 * length + 1.45               # just past the field lines
    parts = _equivalent_circuit(items, x_arrow + 1.35, cy + 0.3)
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
_BODE_STYLES = ("chartblue,line width=1.5pt", "islandblue,line width=1.5pt", "black,line width=2.0pt",
                "driftred,line width=1.5pt,densely dashed")
_LOG_F = (-2.0, 1.0)  # log10(f / f0) range


def _normalized_coil(zeta: float, x: np.ndarray) -> np.ndarray:
    """``coil_rlc_transfer`` on s = 2 pi i f for a unit-f0 open-load coil of damping ``zeta``."""
    inductance, capacitance = 1.0, 1.0 / (2 * np.pi) ** 2   # omega0 = 2 pi: f0 = 1
    resistance = 2.0 * zeta * np.sqrt(inductance / capacitance)
    return coil_rlc_transfer(2j * np.pi * x, resistance, inductance, capacitance)


def inductive_coil_rlc_bode(*, labels: bool = True) -> Diagram:
    r"""Gain and phase lag of a pick-up coil's RLC circuit against frequency, for four damping ratios.

    The coil and its cable form a second-order low-pass circuit (the
    equivalent circuit of :func:`inductive_sensor_chain`).  $H$ is the
    voltage the acquisition sees divided by the coil's EMF, $f_0$ the
    resonance of the coil inductance $L$ with the shunt capacitance $C$,
    and $\zeta$ the damping ratio set by the resistances.  Well below $f_0$ the
    gain is 1 (0 dB) and the output is in phase with the EMF: the coil
    reads $-N\,\mathrm{d}\Phi/\mathrm{d}t$ faithfully.  At $f_0$ the gain
    is $1/2\zeta$ and the output lags by $90^\circ$; a lightly damped coil
    rings there, which is why a coil is used only well below its
    self-resonance or damped with a matched load ($\zeta \approx 1/\sqrt2$
    keeps the gain flat up to $f_0$).  Above $f_0$ the signal is shunted
    away, falling 40 dB per decade, and the lag tends to $180^\circ$.  The
    right panel shows the lag -- the delay of the output behind the EMF --
    which is a physical quantity and the same under either Fourier sign
    convention; VAFT's convention, ratified on #2385, is $e^{+i\omega t}$
    with $H$ evaluated at $s = +i\omega$.

    Parameters
    ----------
    labels : bool
        Draw region labels, the curve legend and the note.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds the gain chart and the lag chart (``"gain"``,
        ``"lag"``), each a :class:`Chart` in data coordinates, and the
        damping ratios.

    References
    ----------
    The coil-and-cable equivalent circuit and its resonance follow
    Hutchinson (2002), ch. 2, Strait (2006) and Moret et al. (1998), whose
    Eqs. (3)-(4) write the probe transfer in the Laplace variable.  Full
    citations are in the module docstring, [1], [2] and [4].
    """
    _check_labels(labels)
    x = np.logspace(*_LOG_F, 601)
    lx = np.log10(x)
    gain = Chart(x_range=_LOG_F, y_range=(-40.0, 30.0))
    lag = Chart(x_range=_LOG_F, y_range=(0.0, 205.0))
    curve_styles_gain, curve_styles_lag = {}, {}
    for zeta, style in zip(BODE_DAMPING, _BODE_STYLES):
        h = _normalized_coil(zeta, x)
        key = f"zeta={zeta:.3g}"
        gain.curves[key] = np.round(np.c_[lx, 20 * np.log10(np.abs(h))], 9)
        # the output's delay behind the EMF as an angle: the same under either Fourier sign
        lag.curves[key] = np.round(np.c_[lx, -np.degrees(np.unwrap(np.angle(h)))], 9)
        curve_styles_gain[key] = style
        curve_styles_lag[key] = style
    for chart in (gain, lag):
        chart.curves["f0"] = np.array([[0.0, chart.y_range[0]], [0.0, chart.y_range[1]]])
    gain.labels.update({"flat": (-1.1, 6.0), "peak": (-0.38, 25.0), "shunt": (0.78, -8.0)})
    lag.labels.update({"lag_low": (-1.35, 42.0), "lag_high": (0.5, 195.0)})
    x_ticks = [-2.0, -1.0, 0.0, 1.0]
    x_text = ["$10^{-2}$", "$10^{-1}$", "$1$", "$10$"]
    gain_scene = render_chart(
        gain, x_label="$f / f_0$", y_label="gain $|H|$ [dB]",
        curve_styles={"f0": "black!45,densely dotted,line width=0.9pt", **curve_styles_gain},
        region_text={"flat": "reads the EMF", "peak": "rings",
                     "shunt": "shunted"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("flat", "peak", "shunt")},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=[-40.0, -20.0, 0.0, 20.0])
    lag_scene = render_chart(
        lag, x_label="$f / f_0$", y_label="phase lag [deg]",
        curve_styles={"f0": "black!45,densely dotted,line width=0.9pt", **curve_styles_lag},
        region_text={"lag_low": "in phase well below $f_0$", "lag_high": "lag $\\to 180^\\circ$ above $f_0$"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("lag_low", "lag_high")},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=[0.0, 90.0, 180.0])
    gap = CHART_WIDTH + 3.2
    scene = _axis_titles(gain_scene + lag_scene.transformed(offset=(gap, 0.0)))
    items: List = list(scene.items)
    if labels:
        # one legend row shared by both panels, centred under the figure
        names = ("$\\zeta = 0.05$", "$\\zeta = 0.2$", "$\\zeta = 1/\\sqrt{2}$", "$\\zeta = 1.5$")
        _legend_row(items, list(zip(_BODE_STYLES, names)), 0.5 * (2 * CHART_WIDTH + 3.2), -1.9, 3.3)
        items.append(Label((0.0, CHART_HEIGHT + 1.0), "$H$: coil output over its EMF;\\quad $f_0$: $LC$ resonance;\\quad $\\zeta$: damping ratio (open load)",
                           "small label,text=black!70", anchor="south west", role="note"))
    model = {"gain": gain, "lag": lag, "damping": BODE_DAMPING}
    return Diagram("inductive_coil_rlc_bode", Scene(tuple(items)), model=model)


# ----------------------------------------------------------------------------- integrators

#: the integrators compared: (key, legend text, style)
_INTEGRATORS = (
    ("ideal", "ideal integrator", "black,line width=1.5pt,dash pattern=on 0.1pt off 2.4pt"),
    ("leaky", "leaky, $\\tau_\\mathrm{leak} = 10$ ms", "chartblue,line width=1.8pt"),
    ("passive", "passive $RC = 1$ ms", "islandblue,line width=1.6pt,densely dashed"),
    ("digital", "trapezoid, $f_s = 1$ MHz", "driftred,line width=1.8pt"),
)
#: parameters of the comparison [s, s, s, Hz]
INTEGRATOR_PARAMETERS = {"tau_int": 1e-3, "tau_leak": 1e-2, "rc": 1e-3, "sample_rate": 1e6}


def integrator_response_and_drift(*, labels: bool = True) -> Diagram:
    r"""Fraction of an ideal integration each integrator delivers, and the drift a constant offset causes.

    An inductive sensor measures $\mathrm{d}\Phi/\mathrm{d}t$, so its
    signal must be integrated to give the flux or field.  The left panel
    shows, for a sinusoid, the gain of each integrator divided by the gain
    of an ideal one.  A leaky analog integrator ($\tau_\mathrm{leak} =
    10$ ms) and a passive RC integrator ($RC = 1$ ms) integrate correctly
    only above their corner frequency $1/2\pi\tau$; below it they lose the
    slow part of the flux.  A trapezoidal digital integrator ($f_s = 1$
    MHz) has no phase error but its gain falls towards the Nyquist
    frequency $f_s/2$, beyond which a sampled signal does not exist; the
    analog curves continue past it.  In the middle band all four agree.
    The right panel shows why integrators leak at all: a constant input
    offset $V_\mathrm{off}$ -- an amplifier offset or a digitizer bias --
    ramps without bound through an ideal integrator but levels off at
    $V_\mathrm{off}\tau_\mathrm{leak}/\tau_\mathrm{int}$ through a leaky
    one.  A passive RC integrator drifts like the leaky one and a
    trapezoidal digital integrator like the ideal one.  The leak bounds the
    drift at the cost of the slow signal: the trade-off every long-pulse
    magnetic diagnostic has to settle.

    Parameters
    ----------
    labels : bool
        Draw region labels, the legend and the notes.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds ``"response"`` (gain over the ideal
        integrator's against $\log_{10} f$) and ``"drift"`` (output over the
        leaky level-off value against $t/\tau_\mathrm{leak}$) charts and the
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
    # the two analog corners 1/(2 pi tau): where the leaky and the passive integrator fall to 1/sqrt2
    corners = {"leaky": np.log10(1 / (2 * np.pi * p["tau_leak"])), "passive": np.log10(1 / (2 * np.pi * p["rc"]))}
    response.labels.update({"slow": (1.75, 1.24), "plateau": (3.7, 0.88), "nyq": (nyquist - 0.4, 1.24)})
    response_scene = render_chart(
        response, x_label="frequency $f$ [Hz]", y_label="gain / ideal gain",
        curve_styles={"nyquist": "black!45,densely dotted,line width=0.9pt",
                      **{key: style for key, _, style in _INTEGRATORS[1:]}, "ideal": _INTEGRATORS[0][2]},
        region_text={"slow": "slow flux lost below each corner", "plateau": "all four $\\approx 1$ here",
                     "nyq": "$f_s/2$"} if labels else {},
        region_styles={"slow": REGION_STYLE, "plateau": REGION_STYLE, "nyq": REGION_STYLE},
        x_ticks=[0.0, 2.0, 4.0, 6.0], x_tick_text=["$1$", "$10^2$", "$10^4$", "$10^6$"],
        y_ticks=[0.0, 0.5, 1.0])
    if labels:  # one leader from the label down to each analog corner
        leaders = []
        for key, xc in corners.items():
            tail, tip = response.to_cm([xc, 1.16]), response.to_cm([xc, 2 ** -0.5 + 0.04])
            leaders.append(Arrow(tuple(map(float, tail)), tuple(map(float, tip)), "->,black!60,line width=0.7pt",
                                 role=f"region_slow:{key}"))
        response_scene = response_scene + Scene(tuple(leaders))
    # drift of a constant offset, normalized to the leaky integrator's level-off value
    t = np.linspace(0.0, 5.0, 501)                    # t / tau_leak
    tau_leak, tau_int = p["tau_leak"], p["tau_int"]
    level = tau_leak / tau_int
    drift = Chart(x_range=(0.0, 5.0), y_range=(0.0, 3.0))
    drift.curves["ideal"] = np.round(np.c_[t, integrator_offset_drift(t * tau_leak, 1.0, tau_int) / level], 9)
    drift.curves["leaky"] = np.round(np.c_[t, integrator_offset_drift(t * tau_leak, 1.0, tau_int, tau_leak) / level], 9)
    drift.curves["level"] = np.array([[0.0, 1.0], [5.0, 1.0]])
    drift.labels.update({"ramp": (1.0, 2.5), "sat": (3.6, 1.3)})
    drift_scene = render_chart(
        drift, x_label="$t / \\tau_\\mathrm{leak}$",
        y_label="$V_\\mathrm{out}\\,\\tau_\\mathrm{int} / (V_\\mathrm{off}\\,\\tau_\\mathrm{leak})$",
        curve_styles={"level": "black!35,dashed,line width=0.6pt",
                      "ideal": _INTEGRATORS[0][2],
                      "leaky": _INTEGRATORS[1][2]},
        region_text={"ramp": "ideal: ramps forever", "sat": "leaky: levels off at 1"} if labels else {},
        region_styles={"ramp": REGION_STYLE, "sat": REGION_STYLE},
        x_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], y_ticks=[0.0, 1.0, 2.0, 3.0])
    gap = CHART_WIDTH + 3.4
    items: List = list(_axis_titles(response_scene + drift_scene.transformed(offset=(gap, 0.0))).items)
    if labels:
        # each panel's own legend: the left compares all four, the right only drifts an ideal and a leaky one
        entries = [(style, name) for _, name, style in _INTEGRATORS]
        _legend_row(items, entries[:2], 0.5 * CHART_WIDTH, -1.9, 4.6)
        _legend_row(items, entries[2:], 0.5 * CHART_WIDTH, -2.55, 4.6)
        # tau_leak only scales the normalized drift axes, so the right legend does not quote it
        _legend_row(items, [entries[0], (entries[1][0], "leaky integrator")], gap + 0.5 * CHART_WIDTH, -1.9, 4.6)
        items.append(Label((gap + 0.5 * CHART_WIDTH, -2.55),
                           "passive RC drifts like the leaky one, trapezoid like the ideal one",
                           "small label,text=black!70", anchor="center", role="legend:note"))
        items.append(Label((0.0, CHART_HEIGHT + 1.0),
                           "Gain relative to an ideal integrator, for a sinusoid",
                           "small label,text=black!70", anchor="south west", role="note"))
        items.append(Label((gap, CHART_HEIGHT + 1.0), "A constant input offset from $t = 0$",
                           "small label,text=black!70", anchor="south west", role="note"))
    model = {"response": response, "drift": drift, "parameters": dict(p)}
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
