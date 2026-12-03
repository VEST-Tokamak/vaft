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
    assert m["nodes"] == ["field", "coil", "circuit", "integrator", "observable"]
    assert m["edges"] == list(zip(m["nodes"], m["nodes"][1:]))
    assert [k for k in m["nodes"] if m["band"][k] == "measured"] == ["coil", "circuit", "integrator"]
    assert m["band"]["field"] == "physics" and m["band"]["observable"] == "inferred"
    assert set(boxes(chain)) == set(m["nodes"])
    assert {f"edge:{a}->{b}" for a, b in m["edges"]} == set(edges(chain))


def test_chain_layout_is_clean(chain):
    assert_clean(check_layout(chain, fit=HAS_TEX))


def test_schematic_parts_sit_left_to_right_under_their_stages(chain):
    parts = chain.model["parts"]
    xs = [parts[k][0] for k in ("coil", "shunt", "load", "integrator", "adc")]
    assert xs == sorted(xs)
    # every schematic piece lies below the stage boxes and their caveats
    circuit = [it for it in chain.scene.items if it.role.startswith("circuit")]
    top = max(max(p[1] for p in it.points) if hasattr(it, "points") else
              (it.at[1] if hasattr(it, "at") else max(it.start[1], it.end[1])) for it in circuit)
    assert top < min(r.y0 for r in boxes(chain).values()) - 1.5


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
def test_axis_titles_share_one_size_and_the_legend_is_one_row(name):
    from vaft.diagram._inductive_sensor import AXIS_FONT
    d = getattr(vaft.diagram, name)()
    titles = [it for it in d.scene.items if isinstance(it, Label) and it.style.split(",")[0] in ("xlabel", "ylabel")]
    assert len(titles) == 4 and all(it.style.endswith(f"font={AXIS_FONT}") for it in titles)
    rows = {round(it.at[1], 9) for it in d.scene.items if isinstance(it, Label) and it.role == "legend"}
    assert len(rows) == 1


def test_bode_region_labels_clear_every_curve():
    d = vaft.diagram.inductive_coil_rlc_bode()
    gain = d.model["gain"]
    x, y = gain.labels["shunt"]
    for key, curve in gain.curves.items():
        if key.startswith("zeta"):
            near = np.abs(curve[:, 0] - x) < 0.25      # the label's half-width in log10(f/f0)
            assert np.all(np.abs(curve[near, 1] - y) > 4.0), key   # and half-height in dB, with margin
