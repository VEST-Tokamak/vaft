"""particle_trajectory.v1 replays (#2003/#2004): exact states, contract and domain."""

import copy

import numpy as np
import pytest

from vaft.data.particle import decode_timebase
from vaft.diagram._particle_replay import (
    CASE_DOMAINS,
    PHYSICAL_SPECIES,
    validate_trajectory_meta,
)
from vaft.diagram._replay import RECIPES, make_payload, validate_payload
from vaft.process.particle import (
    particle_motion_case,
    sample_guiding_center,
    trace_guiding_center,
)

CASES = [r for r in RECIPES if "case" in r]
EXB = next(r for r in RECIPES if r["builder"] == "exb_drift")


@pytest.fixture(scope="module")
def payloads():
    return {r["case"]: make_payload(r) for r in CASES}


def rows(data, index):
    return {r["role"]: r for r in data["static"] + data["states"][index]}


def test_three_case_recipes_are_declared_once():
    assert [r["case"] for r in CASES] == ["gyration", "grad_b_drift", "curvature_drift"]
    assert len({f"{r['builder']}--{r['variant']}" for r in RECIPES}) == len(RECIPES)


@pytest.mark.parametrize("case", ["gyration", "grad_b_drift", "curvature_drift"])
def test_states_are_native_boris_nodes_and_dense_gc_samples(payloads, case):
    data = payloads[case]
    meta = data["parameters"]["trajectory_meta"]
    selection = meta["driver"]["selection"]
    native = decode_timebase(selection["native_timebase"])
    comparison = particle_motion_case(case)
    # The encoded recurrence reproduces the integrator's timestamps bit for bit.
    assert np.array_equal(native, comparison.full.time)
    assert np.array_equal(native[selection["indices"]], data["driver"]["values"])
    trail = rows(data, 0)["particle_trail"]["points"]
    gc_trail = rows(data, 0)["gc_trail"]["points"]
    for i in (0, len(data["states"]) // 2, len(data["states"]) - 1):
        state = rows(data, i)
        # Markers are exactly the static trails' points: one transform, no interpolation.
        assert state["particle_marker"]["at"] == trail[selection["indices"][i]]
        assert state["gc_marker"]["at"] == gc_trail[i]
        assert state["gyroradius"]["start"] == gc_trail[i]
    assert {r["role"] for r in data["static"]} >= {"particle_trail", "gc_trail"}
    moving = {"particle_marker", "gc_marker", "gyroradius"} | ({"gc_radius"} if case == "curvature_drift" else set())
    assert {r["role"] for r in data["states"][0]} == moving


def test_static_builder_state_agrees_at_a_stored_time(payloads):
    import vaft.diagram as diagram

    data = payloads["grad_b_drift"]
    meta = data["parameters"]["trajectory_meta"]
    i = len(data["states"]) // 2
    t = data["driver"]["values"][i]
    comparison = particle_motion_case("grad_b_drift")
    model = diagram.grad_b_drift(time=t).model
    index = meta["driver"]["selection"]["indices"][i]
    assert np.array_equal(model.particle_position, comparison.full.position[index])
    gc = comparison.guiding_center
    dense = sample_guiding_center(
        gc.charge, gc.mass, gc.position[0], gc.p_parallel[0], gc.mu, gc.field,
        time=data["driver"]["values"], dt=gc.metadata["max_step_s"],
    )
    # The static scene interpolates GC nodes linearly; the replay uses dense output.
    np.testing.assert_allclose(model.gc_position, dense.position[i], atol=1e-6)


def test_sample_guiding_center_reuses_the_trace_steps():
    from vaft.process.particle_fields import mirror_particle_field

    field = mirror_particle_field()
    args = (1.0, 1.0, np.zeros(3), 0.2, 0.1, field)
    native = trace_guiding_center(*args, duration=30.0, dt=0.2)
    t = np.linspace(0.0, 30.0, 301)
    sampled = sample_guiding_center(*args, time=t, dt=0.2)
    assert sampled.metadata["native_step_time_s"] == native.time.tolist()
    assert sampled.metadata["sampling"] == "dense_output"
    assert np.array_equal(sampled.time, t)
    assert np.array_equal(sampled.position[-1], native.position[-1])
    np.testing.assert_allclose(sampled.position, native.sample(t)["position"], atol=2e-4)
    with pytest.raises(ValueError):
        sample_guiding_center(*args, time=[0.0], dt=0.2)
    with pytest.raises(ValueError):
        sample_guiding_center(*args, time=[0.0, 2.0, 1.0], dt=0.2)


def test_terminated_trace_returns_only_reached_samples():
    from dataclasses import replace

    from vaft.process.particle_fields import slab_particle_field

    field = replace(slab_particle_field(), contains=lambda x: x[1] < 0.5)
    sampled = sample_guiding_center(
        1.0, 1.0, np.zeros(3), 0.0, 0.5, field, time=np.linspace(0, 100, 101), dt=0.2
    )
    assert sampled.termination == "outside_domain"
    assert 1 < len(sampled.time) < 101


def _corrupt(data, change):
    data = copy.deepcopy(data)
    meta = data["parameters"]["trajectory_meta"]
    change(meta, data)
    return meta, data


@pytest.mark.parametrize(
    "change",
    [
        lambda m, d: m["species"][0].update(charge=1.0),  # normalized key in unit_si
        lambda m, d: m["units"].update(time="normalized time"),
        lambda m, d: m["species"][0].update(mass_kg=2.0),
        lambda m, d: m["driver"]["selection"]["indices"].__setitem__(1, 0),
        lambda m, d: m["driver"].update(quantity="bounce_phase"),
        lambda m, d: m["validity"].update(static_fields=False),
        lambda m, d: m["validity"].update(fidelity="exact"),
        lambda m, d: m["trajectories"]["guiding_center"][0].update(sampling="linear"),
        lambda m, d: d["observables"][0].update(unit="m/s"),
        lambda m, d: m["controls_domain"][0].update(name="speed"),
        lambda m, d: m.update(schema="particle_trajectory.v2"),
        lambda m, d: d["observables"][0].update(unit="normalized length"),  # mixed units
        lambda m, d: m["field"].update(units="normalized"),
        lambda m, d: m.update(trajectories={}),
        lambda m, d: m["trajectories"]["guiding_center"].clear(),
        lambda m, d: m["validity"].update(fidelity="analytic_limit"),  # with dense sampling
        lambda m, d: m["controls_domain"][1].update(default=9.0),
        lambda m, d: m["controls_domain"][0].update(default=0.5),
        lambda m, d: m["driver"].update(unit="ms"),
        lambda m, d: m.update(units=None),
        lambda m, d: m["species"][0].update(charge_C="1"),
        lambda m, d: m.update(controls_domain=None),
    ],
)
def test_inconsistent_metadata_is_refused(payloads, change):
    meta, data = _corrupt(payloads["gyration"], change)
    with pytest.raises(ValueError):
        validate_trajectory_meta(meta, data)
    with pytest.raises(ValueError):
        validate_payload(data)


def test_metadata_inside_the_model_parameters_is_refused(payloads):
    # #2488 would project parameters.model.* as fixed model parameters.
    meta, data = _corrupt(payloads["gyration"], lambda m, d: d["parameters"].update(model={"trajectory_meta": m}))
    with pytest.raises(ValueError, match="beside parameters.model"):
        validate_payload(data)


def test_physical_species_must_match_codata(payloads):
    def physical(m, d):
        m["units"]["system"] = "physical_si"
        charge, mass = PHYSICAL_SPECIES["D+"]
        m["species"] = [{"id": "D+", "label": "deuteron", "charge_C": charge, "mass_kg": mass}]
        for record in m["trajectories"]["full_orbit"] + m["trajectories"]["guiding_center"]:
            record["species"] = "D+"

    meta, data = _corrupt(payloads["gyration"], physical)
    validate_trajectory_meta(meta, data)
    meta["species"][0]["mass_kg"] *= 2
    with pytest.raises(ValueError, match="CODATA"):
        validate_trajectory_meta(meta, data)


def test_exb_replay_carries_normalized_metadata_without_changing_states():
    data = make_payload(EXB)
    meta = data["parameters"]["trajectory_meta"]
    validate_trajectory_meta(meta, data)
    assert meta["units"]["system"] == "normalized"
    assert [s["id"] for s in meta["species"]] == ["ion", "electron"]
    assert {r["sampling"] for r in meta["trajectories"]["guiding_center"]} == {"analytic"}
    assert set(data["parameters"]) == {*EXB["parameters"], "model", "trajectory_meta"}
    shifted = copy.deepcopy(data)
    shifted["parameters"]["trajectory_meta"]["driver"]["selection"]["dt"] *= 1.5
    with pytest.raises(ValueError, match="integrator nodes"):
        validate_payload(shifted)


@pytest.mark.parametrize("case", sorted(CASE_DOMAINS))
def test_controls_domain_corners_complete_and_charge_reverses_drift(case):
    domain = {p["name"]: p for p in CASE_DOMAINS[case]}
    pitch = domain["pitch_angle"]
    assert pitch["min"] <= pitch["default"] <= pitch["max"]
    # Signed charge reverses the drift: along y in the slab (grad B along x,
    # B along z), along z for the toroidal curvature reference.
    axis = 1 if case == "grad_b_drift" else 2
    for angle in (pitch["min"], pitch["max"]):
        drift = {}
        for charge in domain["charge"]["values"]:
            comparison = particle_motion_case(case, charge=charge, pitch_angle=angle)
            assert comparison.full.termination == "completed"
            assert comparison.guiding_center.termination == "completed"
            gc = comparison.guiding_center.position
            drift[charge] = gc[-1, axis] - gc[0, axis]
        if case != "gyration":
            assert drift[1.0] * drift[-1.0] < 0


@pytest.mark.parametrize(
    "case, formulas, roles",
    [
        ("gyration", {"gyrofrequency", "larmor_radius"}, {"b_direction"}),
        ("grad_b_drift", {"gyrofrequency", "larmor_radius", "grad_b_drift_velocity"},
         {"b_direction", "grad_b_direction", "drift_direction"}),
        ("curvature_drift", {"gyrofrequency", "larmor_radius", "curvature_drift_velocity"},
         {"b_direction", "curvature_direction", "drift_direction"}),
    ],
)
def test_side_panel_and_direction_triad(payloads, case, formulas, roles):
    import vaft.formula.particle as formula
    from vaft.diagram._equations import formula_equation

    data = payloads[case]
    # Equations are the canonical formula definitions, not restated physics.
    expected = {formula_equation(getattr(formula, name)) for name in formulas}
    assert {e["tex"] for e in data["panel"]["equations"]} == expected
    static_roles = {r["role"] for r in data["static"]}
    assert roles <= static_roles
    assert data["panel"]["conventions"][0].startswith("Right-handed Cartesian")
    headline = {"gyration": "gyrofrequency", "grad_b_drift": "grad_b_drift_velocity",
                "curvature_drift": "curvature_drift_velocity"}[case]
    # One representative canonical equation is drawn inside the figure.
    assert data["panel"]["headline"] == formula_equation(getattr(formula, headline))
    assert any("DOP853" in item for item in data["panel"]["parameters"])
    # One frame: every axis/vector shares an origin left of the orbit, clear of the trail.
    trail = np.asarray(rows(data, 0)["particle_trail"]["points"])
    arrows = [r for r in data["static"] if r["type"] == "arrow" and r["role"] != "field_line"]
    assert len({tuple(r["start"]) for r in arrows}) == 1
    assert arrows[0]["start"][0] < trail[:, 0].min()


def test_drift_directions_in_the_panel_follow_the_integrated_orbit(payloads):
    conventions = " ".join(payloads["grad_b_drift"]["panel"]["conventions"])
    # Slab: B along +z, grad|B| along +x, so a positive charge drifts along +y.
    assert r"\nabla|\mathbf{B}| \parallel +\hat{\mathbf{x}}" in conventions
    assert r"\mathbf{v}_{\nabla B} \parallel +\hat{\mathbf{y}}" in conventions
    curvature = " ".join(payloads["curvature_drift"]["panel"]["conventions"])
    assert r"\mathbf{v}_R \parallel +\hat{\mathbf{z}}" in curvature
    assert r"\mathbf{B} \parallel +\hat{\phi}" in curvature


@pytest.mark.parametrize(
    "panel",
    [
        "text",
        {"conventions": [""]},
        {"equations": [{"label": "x"}]},
        {"conventions": ["a"], "extra": []},
        {"headline": ""},
        {"headline": ["x"]},
        {"parameters": [1]},
        {"conventions": "text"},
        {"parameters": {"a": "b"}},
    ],
)
def test_malformed_side_panel_is_refused(payloads, panel):
    data = copy.deepcopy(payloads["gyration"])
    data["panel"] = panel
    with pytest.raises(ValueError, match="side panel"):
        validate_payload(data)


@pytest.mark.parametrize(
    "value, tex",
    [(0.05, "0.05"), (1e-9, "10^{-9}"), (-2.5e-5, r"-2.5\times10^{-5}"), (9.996e-5, "10^{-4}"),
     (-0.009996, "-10^{-2}"), (99996.0, "10^{5}"), (1e4, "10^{4}"), (0.0, "0")],
)
def test_tex_number_normalises_the_mantissa(value, tex):
    from vaft.diagram._particle_replay import _tex_number

    assert _tex_number(value) == tex


def test_ordering_warning_names_the_ordering_that_raised_it(payloads):
    text = payloads["curvature_drift"]["panel"]["parameters"][-1]
    # The curvature reference warns on rho/R_c, not on the vanishing rho/L_B.
    assert r"\rho/R_c = 0.103" in text and "warning raised" in text
    assert "warning" not in payloads["grad_b_drift"]["panel"]["parameters"][-1]


@pytest.mark.parametrize(
    "case, labels",
    [
        ("gyration", {"x", "y", "z ∥ B"}),
        ("grad_b_drift", {"x ∥ ∇|B|", "y ∥ v∇B", "⊙ z ∥ B"}),
        # The toroidal reference uses cylindrical axes: R_c, B and v_R lie
        # exactly along R, phi and Z at the final guiding centre.
        # The origin (R = 0) on the symmetry axis is drawn too.
        ("curvature_drift", {"R ∥ Rc", "φ ∥ B", "Z ∥ vR", "O (R = 0)"}),
    ],
)
def test_frame_axes_name_the_parallel_physical_directions(payloads, case, labels):
    data = payloads[case]
    frame = {r["text"] for r in data["static"] if r["type"] == "label"}
    assert frame == labels


def test_frame_is_the_same_fraction_of_every_scene(payloads):
    from vaft.diagram._particle_replay import FRAME_LENGTH

    for data in payloads.values():
        x0, y0, x1, y1 = data["bounds"]
        size = max(x1 - x0, y1 - y0) - 0.8  # scene_payload pads 0.4 cm per side
        arrows = [r for r in data["static"] if r["type"] == "arrow"]
        lengths = [np.hypot(*np.subtract(r["end"], r["start"])) for r in arrows]
        # The longest projected axis is the full frame length (some fore-shorten).
        assert max(lengths) / size == pytest.approx(FRAME_LENGTH, rel=0.05)


def test_curvature_replay_joins_the_origin_to_the_moving_guiding_centre(payloads):
    data = payloads["curvature_drift"]
    origin = next(r for r in data["static"] if r["type"] == "marker" and r["role"] == "symmetry_axis")
    for i in (0, len(data["states"]) - 1):
        state = rows(data, i)
        assert [list(map(float, p)) for p in state["gc_radius"]["points"]] == [
            list(map(float, origin["at"])), list(map(float, state["gc_marker"]["at"]))]
    assert "gc_radius" not in {r["role"] for r in payloads["grad_b_drift"]["states"][0]}
