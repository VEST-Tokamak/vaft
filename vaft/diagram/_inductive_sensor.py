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
from ._scene import Arrow, Label, Polyline, Scene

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
    ("coil", "Pick-up coil\\\\area $NA$",
     "polarity, alignment,\\\\finite size", "measured"),
    ("circuit", "Coil, cable, load\\\\$R$, $L$, $C$, $R_L$",
     "self-resonance $f_0$,\\\\cable pick-up", "measured"),
    ("integrator", "Integrator\\\\analog or digital",
     "offset drift, leak,\\\\sampling", "measured"),
    ("observable", "Calibrated\\\\$B$, $\\Phi$ or $I$",
     "calibration of $NA$;\\\\enclosed $\\neq$ plasma $I$", "inferred"),
)
_BANDS = {"physics": "Physics", "measured": "Measured: a voltage", "inferred": "Inferred"}
_STEP = 4.0   # column pitch [cm]
_BOX_W, _BOX_H = 3.1, 1.5


def _schematic(items: List, columns: Dict[str, float], y: float) -> Dict[str, Tuple[float, float]]:
    """The sensor circuit along ``y``: coil and R, shunt C and load, integrator, digitizer.

    Each part sits under the column of the stage it belongs to; returns where
    the parts are, for the tests.
    """
    g = y - 1.45                                       # ground rail height
    xc, xr, xi = columns["coil"], columns["circuit"], columns["integrator"]
    parts: Dict[str, Tuple[float, float]] = {}
    # the coil drawn as its EMF source, then its own inductance and resistance in series (the equivalent circuit)
    coil_left = xc - 1.45
    items += cc.pickup_coil((coil_left + 0.1, y + 0.75), length=1.0, radius=0.28, turns=5)
    items.append(Arrow((coil_left - 0.75, y + 0.75), (coil_left + 0.95, y + 0.75), "->,islanddark,line width=1.1pt",
                       role="circuit:field"))
    items.append(Label((coil_left - 0.8, y + 0.75), "$B_n$", "small label,text=islanddark", anchor="east",
                       role="circuit:field"))
    items.append(Label((coil_left + 0.1, y + 1.1), "emf", "small label,text=black!60", anchor="south",
                       role="circuit:emf"))
    items.append(cc.wire([(coil_left + 0.55, y + 0.47), (coil_left + 0.55, y), (xc - 0.75, y)]))
    items += cc.inductor((xc - 0.75, y), (xc + 0.05, y), body=0.7)
    items.append(Label((xc - 0.35, y + 0.35), "$L$", "small label", anchor="south", role="circuit:L"))
    items += cc.resistor((xc + 0.05, y), (xc + 1.25, y), body=0.8)
    items.append(Label((xc + 0.65, y + 0.25), "$R$", "small label", anchor="south", role="circuit:R"))
    items.append(cc.wire([(coil_left - 0.35, y + 0.47), (coil_left - 0.35, g)]))
    parts["coil"] = (xc - 0.35, y)
    # cable shunt capacitance and the acquisition load to the ground rail
    xcap, xload = xr - 0.6, xr + 0.6
    items.append(cc.wire([(xc + 1.25, y), (xi - 1.55, y)]))
    for x in (xcap, xload):
        items.append(cc.junction((x, y)))
    items += cc.capacitor((xcap, y), (xcap, g))
    items.append(Label((xcap - 0.35, 0.5 * (y + g)), "$C$", "small label", anchor="east", role="circuit:C"))
    items += cc.resistor((xload, y), (xload, g), body=0.8)
    items.append(Label((xload + 0.3, 0.5 * (y + g)), "$R_L$", "small label", anchor="west", role="circuit:RL"))
    parts["shunt"] = (xcap, y)
    parts["load"] = (xload, y)
    # an inverting integrator: input resistor, op-amp, feedback capacitor and an optional leak resistor
    amp = cc.opamp((xi - 0.25, y - 0.3), width=1.05, height=1.2)
    minus, plus, out = amp.terminals["minus"], amp.terminals["plus"], amp.terminals["out"]
    items += cc.resistor((xi - 1.55, y), (minus[0] - 0.35, y), body=0.6, amplitude=0.11)
    items.append(Label((xi - 1.0, y - 0.2), "$R_i$", "small label", anchor="north", role="circuit:Ri"))
    items.append(cc.wire([(minus[0] - 0.35, y), minus]))
    items.append(cc.junction((minus[0] - 0.35, y)))
    items += list(amp.items)
    items.append(cc.wire([plus, (plus[0] - 0.2, plus[1]), (plus[0] - 0.2, g)]))
    top, leak = y + 0.85, y + 1.95
    xo = out[0] + 0.3
    items.append(cc.wire([(minus[0] - 0.35, y), (minus[0] - 0.35, top)]))
    items += cc.capacitor((minus[0] - 0.35, top), (xo, top), gap=0.14, plate_length=0.45)
    items.append(Label((0.5 * (minus[0] - 0.35 + xo), top + 0.3), "$C_i$", "small label", anchor="south",
                       role="circuit:Ci"))
    items.append(cc.wire([(minus[0] - 0.35, top), (minus[0] - 0.35, leak)], style=cc.OPTIONAL))
    items += cc.resistor((minus[0] - 0.35, leak), (xo, leak), body=0.6, amplitude=0.11, style=cc.OPTIONAL)
    items.append(cc.wire([(xo, top), (xo, leak)], style=cc.OPTIONAL))
    items.append(Label((0.5 * (minus[0] - 0.35 + xo), leak + 0.2), "leak $R_f$", "small label,text=black!60",
                       anchor="south", role="circuit:Rf"))
    items.append(cc.wire([out, (xo, out[1]), (xo, top)]))
    items.append(cc.junction((xo, out[1])))
    parts["integrator"] = (xi, y)
    # the digitizer under the observable column
    adc = box(columns["observable"], out[1], 2.5, 0.9, "Digitizer, $f_s$", latex=True, role="circuit:adc",
              style="concept leaf")
    items += list(adc.items)
    items.append(Arrow((xo, out[1]), (adc.x - 0.5 * adc.width - 0.08, out[1]), "->,black,line width=0.9pt",
                       role="circuit:to_adc"))
    parts["adc"] = (adc.x, adc.y)
    # the ground rail under the coil, the shunt elements and the amplifier
    items.append(cc.wire([(coil_left - 0.35, g), (plus[0] - 0.2, g)]))
    for x in (xcap, xload):                            # T-joins on the rail
        items.append(cc.junction((x, g)))
    items += cc.ground((xload + 0.7, g), lead=0.25)
    items.append(cc.junction((xload + 0.7, g)))
    return parts


def inductive_sensor_chain(*, labels: bool = True) -> Diagram:
    r"""The inductive measurement chain from field to calibrated observable, with its circuit underneath.

    Parameters
    ----------
    labels : bool
        Draw the bands and the caveats under each stage.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds the stage ``nodes``, the chain ``edges``, the
        stage of each ``band`` and where the schematic's ``parts`` sit.

    References
    ----------
    The stages, the circuit and the caveats (polarity, finite size,
    self-resonance, cable pick-up, offset drift, calibration, enclosed
    versus plasma current, vessel and eddy currents) follow Hutchinson
    (2002), ch. 2, and Strait (2006); sampling follows Oppenheim and
    Schafer (2010).  Full citations are in the module docstring, [1], [2]
    and [5].
    """
    _check_labels(labels)
    items: List = []
    nodes = [key for key, *_ in _STAGES]
    columns = {key: i * _STEP for i, key in enumerate(nodes)}
    boxes: Dict[str, Box] = {}
    bands = {key: band for key, _, _, band in _STAGES}
    # bands behind the boxes: physics | measured voltages | inferred
    if labels:
        spans = {"physics": ("field", "field"), "measured": ("coil", "integrator"), "inferred": ("observable", "observable")}
        for name, (a, b) in spans.items():
            x0, x1 = columns[a] - 0.5 * _STEP + 0.12, columns[b] + 0.5 * _STEP - 0.12
            items.append(Polyline.of([(x0, -2.35), (x1, -2.35), (x1, 1.55), (x0, 1.55)], BAND_STYLE,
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
    parts = _schematic(items, columns, -5.1)
    model = {"nodes": nodes, "edges": edges, "band": bands, "parts": parts}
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
    lag = Chart(x_range=_LOG_F, y_range=(0.0, 180.0))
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
    gain.labels.update({"flat": (-1.1, 6.0), "peak": (0.55, 22.0), "shunt": (0.78, -8.0)})
    lag.labels.update({"lag_low": (-1.5, 40.0), "lag_high": (-1.1, 160.0)})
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
        region_text={"lag_low": "in phase", "lag_high": "lags by up to $180^\\circ$"} if labels else {},
        region_styles={key: REGION_STYLE for key in ("lag_low", "lag_high")},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=[0.0, 90.0, 180.0])
    gap = CHART_WIDTH + 3.2
    scene = _axis_titles(gain_scene + lag_scene.transformed(offset=(gap, 0.0)))
    items: List = list(scene.items)
    if labels:
        # one legend row shared by both panels, centred under the figure
        names = ("$\\zeta = 0.05$", "$\\zeta = 0.2$", "$\\zeta = 1/\\sqrt{2}$", "$\\zeta = 1.5$")
        _legend_row(items, list(zip(_BODE_STYLES, names)), 0.5 * (2 * CHART_WIDTH + 3.2), -1.9, 3.3)
        items.append(Label((0.0, CHART_HEIGHT + 1.0), "Open-load coil; $f_0$ is its $LC$ resonance",
                           "small label,text=black!70", anchor="south west", role="note"))
    model = {"gain": gain, "lag": lag, "damping": BODE_DAMPING}
    return Diagram("inductive_coil_rlc_bode", Scene(tuple(items)), model=model)


# ----------------------------------------------------------------------------- integrators

#: the integrators compared: (key, legend text, style)
_INTEGRATORS = (
    ("ideal", "ideal integrator", "black,line width=1.2pt,densely dotted"),
    ("leaky", "leaky, $\\tau_\\mathrm{leak} = 10$ ms", "chartblue,line width=1.8pt"),
    ("passive", "passive $RC = 1$ ms", "islandblue,line width=1.6pt,densely dashed"),
    ("digital", "trapezoid, $f_s = 1$ MHz", "driftred,line width=1.8pt"),
)
#: parameters of the comparison [s, s, s, Hz]
INTEGRATOR_PARAMETERS = {"tau_int": 1e-3, "tau_leak": 1e-2, "rc": 1e-3, "sample_rate": 1e6}


def integrator_response_and_drift(*, labels: bool = True) -> Diagram:
    r"""Fraction of an ideal integration each integrator delivers, and the drift a constant offset causes.

    Parameters
    ----------
    labels : bool
        Draw region labels, the legend and the notes.

    Returns
    -------
    Diagram
        ``Diagram.model`` holds ``"response"`` (gain over the ideal
        integrator's against $\log_{10} f$) and ``"drift"`` (output over the
        leaky saturation level against $t/\tau_\mathrm{leak}$) charts and the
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
    f = np.logspace(0.0, np.log10(0.49 * p["sample_rate"]), 801)
    s = 2j * np.pi * f
    ideal = integrator_transfer(s, p["tau_int"])
    ratio = {
        "ideal": np.ones_like(f),
        "leaky": np.abs(integrator_transfer(s, p["tau_int"], p["tau_leak"]) / ideal),
        "passive": np.abs(integrator_transfer(s, p["rc"], p["rc"]) / integrator_transfer(s, p["rc"])),
        "digital": trapezoid_integrator_gain_ratio(f, p["sample_rate"]),
    }
    response = Chart(x_range=(0.0, 6.0), y_range=(0.0, 1.2))
    for key, *_ in _INTEGRATORS:
        response.curves[key] = np.round(np.c_[np.log10(f), ratio[key]], 9)
    nyquist = np.log10(0.5 * p["sample_rate"])
    response.curves["nyquist"] = np.array([[nyquist, 0.0], [nyquist, 1.2]])
    response.labels.update({"slow": (3.3, 0.3), "nyq": (nyquist - 0.4, 1.12)})
    response_scene = render_chart(
        response, x_label="frequency $f$ [Hz]", y_label="gain / ideal gain",
        curve_styles={"nyquist": "black!45,densely dotted,line width=0.9pt",
                      **{key: style for key, _, style in _INTEGRATORS[1:]}, "ideal": _INTEGRATORS[0][2]},
        region_text={"slow": "\\begin{tabular}{c}slow flux lost\\\\below each corner\\end{tabular}", "nyq": "$f_s/2$"} if labels else {},
        region_styles={"slow": REGION_STYLE, "nyq": REGION_STYLE},
        x_ticks=[0.0, 2.0, 4.0, 6.0], x_tick_text=["$1$", "$10^2$", "$10^4$", "$10^6$"],
        y_ticks=[0.0, 0.5, 1.0])
    if labels:  # a leader from the label to the roll-offs, ending clear of the curves
        tail, tip = response.to_cm([2.45, 0.3]), response.to_cm([1.95, 0.3])
        response_scene = response_scene + Scene((Arrow(tuple(map(float, tail)), tuple(map(float, tip)),
                                                       "->,black!60,line width=0.7pt", role="region_slow"),))
    # drift of a constant offset, normalized to the leaky integrator's saturation level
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
        y_label="$V_\\mathrm{out}\\,\\tau_\\mathrm{int} / V_\\mathrm{off}\\tau_\\mathrm{leak}$",
        curve_styles={"level": "black!45,densely dotted,line width=0.9pt",
                      "ideal": _INTEGRATORS[0][2],
                      "leaky": _INTEGRATORS[1][2]},
        region_text={"ramp": "ideal: ramps forever", "sat": "leaky: saturates"} if labels else {},
        region_styles={"ramp": REGION_STYLE, "sat": REGION_STYLE},
        x_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], y_ticks=[0.0, 1.0, 2.0, 3.0])
    gap = CHART_WIDTH + 3.4
    items: List = list(_axis_titles(response_scene + drift_scene.transformed(offset=(gap, 0.0))).items)
    if labels:
        _legend_row(items, [(style, name) for _, name, style in _INTEGRATORS], 0.5 * (2 * CHART_WIDTH + 3.4),
                    -1.9, 5.0)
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
