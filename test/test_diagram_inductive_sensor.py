"""The inductive-sensor family: measurement chain, coil Bode plot, integrators, and the circuit symbols."""

import numpy as np
import pytest
from _diagram_layout import HAS_TEX, assert_clean, boxes, check_layout, edges

import vaft.diagram
from vaft.diagram import _circuit as cc
from vaft.diagram._inductive_sensor import BODE_DAMPING, INTEGRATOR_PARAMETERS, REFERENCES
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


def test_every_citation_is_listed(chain):
    text = " ".join(getattr(it, "text", "") for it in chain.scene.items if it.role.startswith("references"))
    for reference in REFERENCES:
        assert reference.split(",")[0] in text


@pytest.fixture(scope="module")
def bode():
    return vaft.diagram.inductive_coil_rlc_bode()


def test_bode_gain_peaks_at_one_over_two_zeta_and_is_flat_below_resonance(bode):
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
    assert any(it.role.startswith("references") for it in full.scene.items)
    assert not any(it.role.startswith("references") for it in bare.scene.items)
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
