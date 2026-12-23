"""The inductive-sensor family: measurement chain, coil Bode plot, integrators, and the circuit symbols."""

import numpy as np
import pytest
from _diagram_layout import HAS_TEX, assert_clean, boxes, check_layout, edges

import vaft.diagram
from vaft.diagram import _circuit as cc
from vaft.diagram._scene import Label, Marker, Polyline
from vaft.diagram._inductive_sensor import BODE_DAMPING, BODE_REGIMES, INTEGRATOR_PARAMETERS
from vaft.formula.inductive_sensor import coil_rlc_peak, coil_rlc_step_response, trapezoid_integrator_gain_ratio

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


@pytest.mark.parametrize("name", BUILDERS)
def test_layout_is_clean(name):
    assert_clean(check_layout(getattr(vaft.diagram, name)(), fit=HAS_TEX))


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
    assert len(titles) >= 4 and all(it.style.endswith(f"font={AXIS_FONT}") for it in titles)


def test_bode_legend_names_each_regime_and_the_lag_label_sits_at_the_asymptote():
    d = vaft.diagram.inductive_coil_rlc_bode()
    legend = [it.text for it in d.scene.items if isinstance(it, Label) and it.role == "legend"]
    assert len(legend) == len(BODE_DAMPING)
    for regime, text in zip(BODE_REGIMES, legend):
        assert text.startswith(regime) and "\\zeta" in text
    # the names are true of the circuits drawn, judged from the kernels rather than the constants
    from vaft.diagram._inductive_sensor import _normalized_coil, _normalized_coil_parameters
    from vaft.formula.inductive_sensor import coil_rlc_resonance
    peaks = [coil_rlc_peak(*_normalized_coil_parameters(z))[1] for z in BODE_DAMPING]
    assert peaks[0] > 5.0 and 1.5 < peaks[1] < 5.0                      # strong, then moderate resonance
    f = np.logspace(-3, 1, 4001)
    flat = np.abs(_normalized_coil(BODE_DAMPING[2], f))
    assert np.all(np.diff(flat) <= 1e-12) and np.interp(1.0, f, flat) == pytest.approx(2 ** -0.5, rel=1e-6)
    assert coil_rlc_resonance(*_normalized_coil_parameters(BODE_DAMPING[3]))[1] > 1.0   # overdamped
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


def test_chain_coil_impedance_box_holds_l_and_r_but_not_the_emf(chain):
    box_ = [it for it in chain.scene.items if isinstance(it, Polyline) and it.role == "circuit:impedance"][0]
    (x0, y0), (x1, y1) = np.min(box_.points, axis=0), np.max(box_.points, axis=0)
    inside = lambda p: x0 < p[0] < x1 and y0 < p[1] < y1
    for role in ("circuit:L", "circuit:R"):
        assert all(inside(it.at) for it in chain.scene.items if isinstance(it, Label) and it.role == role)
    emf = [it for it in chain.scene.items if isinstance(it, Polyline) and it.role == "circuit:body"]
    assert emf and not any(inside(p) for it in emf for p in it.points)
    texts = " ".join(it.text for it in chain.scene.items if isinstance(it, Label) and it.role.startswith("circuit"))
    for words in ("Coil impedance", "Z_\\mathrm{coil} = R + i\\omega L", "Z_C = 1/i\\omega C", "self-",
                  "ohmic", "R_\\mathrm{load}", "input loading", "Z_\\mathrm{coil} + Z_\\mathrm{sh}"):
        assert words in texts, words
    sections = [it.text for it in chain.scene.items if isinstance(it, Label) and it.role == "circuit:section"]
    assert [s.split(":")[0] for s in sections] == ["coil", "cable", "integrator", "acquisition"]


def test_bode_peaks_sit_below_f0_where_the_kernel_puts_them(bode):
    gain = bode.model["gain"]
    for zeta in BODE_DAMPING:
        key = f"zeta={zeta:.3g}"
        x, g = gain.curves[key].T
        from vaft.diagram._inductive_sensor import _normalized_coil_parameters
        if coil_rlc_peak(*_normalized_coil_parameters(zeta))[0] > 0:     # Butterworth sits on the boundary
            assert zeta < 0.5
            xp, gp = gain.points[key]
            assert xp < 0 and 10 ** xp == pytest.approx(np.sqrt(1 - 2 * zeta**2), rel=1e-9)
            assert gp == pytest.approx(g.max(), abs=0.05) and x[np.argmax(g)] == pytest.approx(xp, abs=0.01)
        else:
            assert key not in gain.points and g.max() <= 1e-6                  # no resonant peak: flat or falling


def test_bode_step_panel_drives_the_circuit_with_an_emf_step(bode):
    from vaft.diagram._inductive_sensor import _normalized_coil_parameters
    step = bode.model["step"]
    for zeta in BODE_DAMPING:
        t, y = step.curves[f"zeta={zeta:.3g}"].T
        assert np.allclose(y, coil_rlc_step_response(t, *_normalized_coil_parameters(zeta)), atol=1e-8)
        overshoot = y.max() - 1.0
        if zeta < 1:   # Ogata's overshoot exp(-pi zeta / sqrt(1 - zeta^2))
            assert overshoot == pytest.approx(np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)), abs=2e-3)
        else:
            assert overshoot <= 1e-9


def test_bode_energy_swaps_between_l_and_c_and_only_resistance_removes_it(bode):
    from vaft.diagram._inductive_sensor import _normalized_coil_parameters
    energy = bode.model["energy"]
    t, w_c = energy.curves["W_C"].T
    _, w_l = energy.curves["W_L"].T
    _, total = energy.curves["total"].T
    assert np.allclose(total, w_c + w_l, atol=1e-8) and total[0] == pytest.approx(1.0)
    # dW/dt = -I^2 R, in units of C/2: d(total)/dt = -2 R C (dy/dt)^2 = -2 R (I^2 / C)... with I^2 = W_L C / L
    r, ell, c = _normalized_coil_parameters(BODE_DAMPING[0])
    rate = np.gradient(total, t)
    assert np.allclose(rate[5:-5], -2 * r * w_l[5:-5] / ell, atol=2e-3)
    assert np.all(np.diff(total) <= 1e-9)
    # weak damping swaps many times; overdamped energy is gone before the first swap would finish
    swaps = np.sum((w_l[1:-1] > w_l[:-2]) & (w_l[1:-1] > w_l[2:]))
    assert swaps >= 5
    _, heavy = energy.curves["total_overdamped"].T
    assert heavy[np.searchsorted(t, 1.0)] < 0.05


@pytest.fixture(scope="module")
def integrators():
    return vaft.diagram.integrator_response_and_drift()


def test_integrator_panel_a_adds_only_the_leak_resistor(integrators):
    roles = [it.role for it in integrators.scene.items]
    assert roles.count("circuit:Rleak") == 1
    texts = " ".join(it.text for it in integrators.scene.items if isinstance(it, Label) and it.role == "circuit:H")
    assert "H_\\mathrm{ideal}(s) = -\\dfrac{1}{R_iC_i\\,s}" in texts
    assert "(s + 1/\\tau)" in texts and "\\tau = R_\\mathrm{leak}C_i" in texts
    assert set(integrators.model["circuits"]) == {"ideal", "leaky"}


def test_integrator_panel_b_rebuild_drifts_under_a_constant_field(integrators):
    origin = integrators.model["origin"]
    t, b = origin["B"].T
    _, v = origin["V"].T
    _, rec = origin["rec"].T
    assert np.ptp(b) == 0 and np.ptp(v) == 0 and v[0] > 0          # constant field, only an offset
    # B_rec = B(0) - (1/NA) int V dt with NA = 1 in display units, by the trapezoid rule on the curve
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    assert np.allclose(rec, b[0] - integral, atol=1e-9) and rec[0] == b[0]


def test_integrator_panel_c_leaky_ratio_is_the_high_pass(integrators):
    lx, leaky = integrators.model["response"].curves["leaky"].T
    omega_tau = 2 * np.pi * 10 ** lx * INTEGRATOR_PARAMETERS["tau_leak"]
    assert np.allclose(leaky, np.abs(1j * omega_tau / (1 + 1j * omega_tau)), atol=1e-8)
