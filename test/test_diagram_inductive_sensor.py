"""The inductive-sensor family: measurement chain, coil Bode plot, integrators, and the circuit symbols."""

import numpy as np
import pytest
from _diagram_layout import HAS_TEX, assert_clean, boxes, check_layout, edges

import vaft.diagram
from vaft.diagram import _circuit as cc
from vaft.diagram._scene import Label, Marker, Polyline
from vaft.diagram._inductive_sensor import BODE_DAMPING, INTEGRATOR_PARAMETERS
from vaft.formula.inductive_sensor import trapezoid_integrator_gain_ratio

BUILDERS = ("inductive_sensor_chain", "inductive_coil_rlc_bode", "integrator_response_and_drift")


@pytest.fixture(scope="module")
def chain():
    return vaft.diagram.inductive_sensor_chain()


def test_chain_runs_field_to_observable_and_separates_measured_from_inferred(chain):
    m = chain.model
    assert m["nodes"] == ["field", "coil", "circuit", "integrator", "digitizer", "observable"]
    assert m["edges"] == list(zip(m["nodes"], m["nodes"][1:]))
    assert [k for k in m["nodes"] if m["band"][k] == "measured"] == ["coil", "circuit", "integrator", "digitizer"]
    assert m["band"]["field"] == "physics" and m["band"]["observable"] == "inferred"
    assert set(boxes(chain)) == set(m["nodes"])
    assert {f"edge:{a}->{b}" for a, b in m["edges"]} == set(edges(chain))


def test_chain_layout_is_clean(chain):
    assert_clean(check_layout(chain, fit=HAS_TEX))


def _y_extent(items):
    ys = []
    for it in items:
        if hasattr(it, "points"):
            ys += [p[1] for p in it.points]
        elif hasattr(it, "start"):
            ys += [it.start[1], it.end[1]]
        else:
            ys.append(it.at[1])
    return min(ys), max(ys)


def test_sensor_and_circuit_sit_above_the_procedure(chain):
    parts = chain.model["parts"]
    xs = [parts[k][0] for k in ("coil", "shunt", "integrator", "adc")]
    assert xs == sorted(xs)
    above = [it for it in chain.scene.items if it.role.startswith(("circuit", "sensor"))]
    lowest, _ = _y_extent(above)
    assert lowest > max(r.y1 for r in boxes(chain).values()) + 1.5


def test_the_sensor_illustration_names_what_it_measures(chain):
    roles = {it.role for it in chain.scene.items}
    assert {"sensor:coil", "sensor:area", "sensor:field", "sensor:flux", "sensor:emf", "sensor:terminal"} <= roles
    text = " ".join(getattr(it, "text", "") for it in chain.scene.items if it.role.startswith("sensor"))
    for symbol in ("B_n", "$N = ", "area $A$", "\\Phi = N A B_n", "\\mathrm{d}\\Phi/\\mathrm{d}t", "$+$", "$-$"):
        assert symbol in text, symbol
    # the field lines thread the coil: they span it along its axis
    coil = [it for it in chain.scene.items if it.role == "sensor:coil" and hasattr(it, "points")][0]
    x_coil = [p[0] for p in coil.points]
    for arrow in [it for it in chain.scene.items if it.role == "sensor:field" and hasattr(it, "start")]:
        assert arrow.start[0] < min(x_coil) and arrow.end[0] > max(x_coil)


@pytest.mark.parametrize("name", BUILDERS)
def test_figures_draw_no_citations_and_the_docstrings_carry_them(name):
    d = getattr(vaft.diagram, name)()
    text = " ".join(getattr(it, "text", "") for it in d.scene.items)
    assert "textsuperscript" not in text and not any(it.role.startswith("references") for it in d.scene.items)
    import vaft.diagram._inductive_sensor as module
    assert "References" in getattr(vaft.diagram, name).__doc__
    for source in ("Hutchinson", "Strait", "Moret", "Oppenheim"):
        assert source in module.__doc__


@pytest.fixture(scope="module")
def bode():
    return vaft.diagram.inductive_coil_rlc_bode()


def test_bode_gain_is_one_over_two_zeta_at_f0_and_flat_below_resonance(bode):
    gain, lag = bode.model["gain"], bode.model["lag"]
    for zeta in BODE_DAMPING:
        key = f"zeta={zeta:.3g}"
        x, g = gain.curves[key].T
        assert g[0] == pytest.approx(0.0, abs=0.05)                       # f = f0/100: reads the EMF
        at_f0 = np.interp(0.0, x, g)
        assert at_f0 == pytest.approx(20 * np.log10(1 / (2 * zeta)), abs=0.05)
        xl, phi = lag.curves[key].T
        assert np.interp(0.0, xl, phi) == pytest.approx(90.0, abs=0.5)     # quadrature at f0
        assert np.all(np.diff(phi) >= -1e-9) and phi[0] >= 0 and phi[-1] < 180


def test_integrator_response_curves_come_from_the_kernels():
    d = vaft.diagram.integrator_response_and_drift()
    p = INTEGRATOR_PARAMETERS
    lx, leaky = d.model["response"].curves["leaky"].T
    corner = np.log10(1 / (2 * np.pi * p["tau_leak"]))
    assert np.interp(corner, lx, leaky) == pytest.approx(2 ** -0.5, abs=1e-3)
    lx, digital = d.model["response"].curves["digital"].T
    assert np.allclose(digital, trapezoid_integrator_gain_ratio(10 ** lx, p["sample_rate"]), atol=1e-8)
    t, ideal = d.model["drift"].curves["ideal"].T
    _, sat = d.model["drift"].curves["leaky"].T
    assert np.allclose(ideal, t, atol=1e-8)                         # ramp of slope 1 in these units
    assert sat[-1] == pytest.approx(1 - np.exp(-5.0), abs=1e-6) and np.all(sat <= ideal + 1e-12)


@pytest.mark.parametrize("name", BUILDERS)
def test_builders_are_exported_deterministic_and_drop_labels(name):
    fn = getattr(vaft.diagram, name)
    assert name in vaft.diagram.__all__
    assert fn().tikz == fn().tikz
    full, bare = fn(), fn(labels=False)
    explanatory = ("legend", "note", "caveat:", "band:")
    assert any(it.role.startswith(explanatory) for it in full.scene.items)
    assert not any(it.role.startswith(explanatory) for it in bare.scene.items)
    with pytest.raises(ValueError):
        fn(labels="yes")


def test_two_terminal_symbols_end_on_their_terminals():
    a, b = (0.0, 0.0), (2.0, 1.0)
    for items in (cc.resistor(a, b), cc.inductor(a, b)):
        assert items[0].points[0] == a and items[0].points[-1] == b
    plates = cc.capacitor(a, b)
    assert plates[0].points[0] == a and plates[-1].points[-1] == b
    amp = cc.opamp((1.0, 0.0), width=1.0, height=1.2)
    assert amp.terminals["out"] == (2.0, 0.0)
    assert amp.terminals["minus"][1] > 0 > amp.terminals["plus"][1]
    with pytest.raises(ValueError):
        cc.resistor((0.0, 0.0), (0.5, 0.0))     # shorter than the symbol body
    # the minus sign stays horizontal whichever way the source points
    for b_end in ((0.0, -2.0), (2.0, 0.0)):
        minus = [it for it in cc.emf_source((0.0, 0.0), b_end) if it.role.endswith(":sign")][-1]
        (x0, y0), (x1, y1) = minus.points
        assert y0 == y1 and x0 != x1


def _segments(polyline):
    pts = np.asarray(polyline.points)
    if polyline.closed:
        pts = np.vstack([pts, pts[:1]])
    return list(zip(pts[:-1], pts[1:]))


def _cross(p, q, a, b, eps=1e-9):
    """Whether segments pq and ab cross at a point interior to both."""
    d1, d2 = q - p, b - a
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < eps:
        return False
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    return eps < t < 1 - eps and eps < u < 1 - eps


def _on_interior(point, polyline, eps=1e-9):
    for a, b in _segments(polyline):
        d = b - a
        length2 = float(d @ d)
        if length2 == 0.0:
            continue
        t = float((point - a) @ d) / length2
        if eps < t < 1 - eps and np.hypot(*(a + t * d - point)) < eps:
            return True
    return False


def test_schematic_wires_never_cross_and_every_t_join_has_a_junction(chain):
    wires = [it for it in chain.scene.items if isinstance(it, Polyline) and it.role == "circuit"]
    dots = {tuple(np.round(it.at, 9)) for it in chain.scene.items if isinstance(it, Marker) and it.role == "circuit"}
    for i, w1 in enumerate(wires):
        for w2 in wires[i + 1:]:
            for p, q in _segments(w1):
                for a, b in _segments(w2):
                    assert not _cross(p, q, a, b), f"wires cross at an unmarked point near {p}"
    for w in wires:
        for end in (np.asarray(w.points[0]), np.asarray(w.points[-1])):
            for other in wires:
                if other is not w and _on_interior(end, other):
                    assert tuple(np.round(end, 9)) in dots, f"T-join at {end} has no junction dot"


@pytest.mark.parametrize("name", ("inductive_coil_rlc_bode", "integrator_response_and_drift"))
def test_axis_titles_share_one_size(name):
    from vaft.diagram._inductive_sensor import AXIS_FONT
    d = getattr(vaft.diagram, name)()
    titles = [it for it in d.scene.items if isinstance(it, Label) and it.style.split(",")[0] in ("xlabel", "ylabel")]
    assert len(titles) == 4 and all(it.style.endswith(f"font={AXIS_FONT}") for it in titles)


def test_bode_legend_is_one_shared_row_and_the_lag_label_sits_at_the_asymptote():
    d = vaft.diagram.inductive_coil_rlc_bode()
    rows = {round(it.at[1], 9) for it in d.scene.items if isinstance(it, Label) and it.role == "legend"}
    assert len(rows) == 1
    x, y = d.model["lag"].labels["lag_high"]
    assert x > 0 and y > 180


def test_only_the_sampled_integrator_stops_at_nyquist():
    d = vaft.diagram.integrator_response_and_drift()
    curves = d.model["response"].curves
    nyquist = np.log10(0.5 * INTEGRATOR_PARAMETERS["sample_rate"])
    assert curves["digital"][-1, 0] < nyquist
    for key in ("ideal", "leaky", "passive"):
        assert curves[key][-1, 0] > nyquist


def test_bode_region_labels_clear_every_curve():
    d = vaft.diagram.inductive_coil_rlc_bode()
    gain = d.model["gain"]
    x, y = gain.labels["shunt"]
    for key, curve in gain.curves.items():
        if key.startswith("zeta"):
            near = np.abs(curve[:, 0] - x) < 0.25      # the label's half-width in log10(f/f0)
            assert np.all(np.abs(curve[near, 1] - y) > 4.0), key   # and half-height in dB, with margin
