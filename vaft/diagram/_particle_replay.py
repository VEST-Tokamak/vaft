"""Particle-motion replays and the ``particle_trajectory.v1`` metadata contract (#2003).

A particle replay is an ordinary replay v1 artifact (:mod:`vaft.diagram._replay`):
the browser selects stored float64 scene states and never integrates or
interpolates. This module adds one versioned block, ``trajectory_meta``, inside
the payload ``parameters`` (never inside a recipe's ``parameters``: those are
builder keywords for the #2488 interaction projection).

``trajectory_meta`` fields
--------------------------
schema
    ``"particle_trajectory.v1"``.
units
    ``{system, time, length}``. ``system`` is ``unit_si`` (SI formulas with an
    illustrative q = +-1 C, m = 1 kg particle), ``physical_si`` (named species
    with CODATA charge and mass) or ``normalized`` (|q| = 1, m_e = 1, fields of
    order one). ``time``/``length`` are ``s``/``m`` for both SI systems and
    ``normalized time``/``normalized length`` otherwise. One system per artifact.
species
    ``[{id, label, charge_C, mass_kg}]`` for the SI systems, ``[{id, label,
    charge, mass}]`` when normalized: the key set is tied to the system, so
    units cannot be mixed. ``physical_si`` ids come from :data:`PHYSICAL_SPECIES`.
field
    :meth:`vaft.data.particle.ParticleField.metadata` for SI fields; a
    ``{name, units: "normalized", static, ...}`` record otherwise.
driver
    ``{kind, quantity, name, unit, selection}``. ``kind``, ``name`` and ``unit``
    equal the replay driver's; ``quantity`` refines the kind (a bounce phase
    is ``kind="phase", quantity="bounce_phase"``). For physical time,
    ``selection`` proves the stored times are integrator nodes:
    ``native_full_orbit_nodes`` (``native_timebase`` as
    :func:`vaft.data.particle.encode_timebase`, plus ``indices``) or
    ``fixed_step_index`` (``t0 + indices * dt``).
trajectories
    ``full_orbit`` and ``guiding_center``: lists of per-species records with
    ``method``, ``termination`` and, for the GC, ``sampling`` in
    :data:`GC_SAMPLINGS` (``dop853_dense_output``: the solver's continuous
    extension of its own accepted steps, never linear interpolation;
    ``analytic``: a closed-form drift exact in that field). ``initialization``
    names the particle-to-GC conversion.
validity
    ``fidelity`` (:data:`FIDELITIES`), ``regime``, ``static_fields`` and the
    ordering maxima; ``None`` means not evaluated, never zero.
stationary_well (optional, #2005)
    ``{coordinate: {name, unit}, s, B, U_eff, potential, static: True}`` on one grid.
controls_domain (optional)
    #2488-shaped parameter declarations (``choice``/``range``) over which the
    Python generator ``reproduce = {callable, kwargs}`` is tested to complete.
    The browser does not evaluate it; #2492 turns it into stored sweeps.
"""

from __future__ import annotations

import numpy as np

from ._scene import Arrow, Marker, Polyline, Scene

SCHEMA = "particle_trajectory.v1"
UNIT_SYSTEMS = {
    "unit_si": ("s", "m"),
    "physical_si": ("s", "m"),
    "normalized": ("normalized time", "normalized length"),
}
#: Observable and driver units understood by the #2488 interaction contract.
OBSERVABLE_UNITS = {"1", "rad", "deg", "s", "m", "T", "normalized time", "normalized length"}
QUANTITIES = {
    "physical_time": {"time"},
    "phase": {"gyrophase", "bounce_phase", "toroidal_angle"},
    "parameter": {"parameter"},
}
GC_SAMPLINGS = {"dop853_dense_output", "analytic", "native"}
FIDELITIES = {"analytic_limit", "native_boris_gc", "external_solver"}
_SPECIES_KEYS = {
    "unit_si": {"id", "label", "charge_C", "mass_kg"},
    "physical_si": {"id", "label", "charge_C", "mass_kg"},
    "normalized": {"id", "label", "charge", "mass"},
}


def _physical_species():
    from scipy.constants import e, m_e, m_p, physical_constants

    m_d = physical_constants["deuteron mass"][0]
    return {"e-": (-e, m_e), "H+": (e, m_p), "D+": (e, m_d)}


#: Named species allowed under ``physical_si``: charge [C], mass [kg].
PHYSICAL_SPECIES = _physical_species()


def validate_trajectory_meta(meta, payload):
    """Raise ValueError unless ``meta`` is a consistent v1 block for ``payload``."""
    if meta.get("schema") != SCHEMA:
        raise ValueError("unsupported particle trajectory schema")
    units = meta.get("units", {})
    system = units.get("system")
    if system not in UNIT_SYSTEMS or (units.get("time"), units.get("length")) != UNIT_SYSTEMS[system]:
        raise ValueError("unit system and its time/length units disagree")
    species = meta.get("species") or []
    ids = [s.get("id") for s in species]
    if not species or len(set(ids)) != len(ids):
        raise ValueError("species must be a nonempty list with unique ids")
    for s in species:
        if set(s) != _SPECIES_KEYS[system]:
            raise ValueError(f"species {s.get('id')!r} keys do not match unit system {system}")
        charge, mass = (s["charge_C"], s["mass_kg"]) if system != "normalized" else (s["charge"], s["mass"])
        if not np.isfinite(charge) or charge == 0 or not np.isfinite(mass) or mass <= 0:
            raise ValueError("species charge must be nonzero and mass positive")
        if system == "unit_si" and (abs(charge) != 1.0 or mass != 1.0):
            raise ValueError("unit_si species are the illustrative q = +-1 C, m = 1 kg particle")
        if system == "physical_si" and PHYSICAL_SPECIES.get(s["id"]) != (charge, mass):
            raise ValueError(f"physical_si species {s['id']!r} must use the CODATA table")
    driver, replay = meta.get("driver", {}), payload["driver"]
    if any(driver.get(k) != replay.get(k) for k in ("kind", "name", "unit")):
        raise ValueError("trajectory driver disagrees with the replay driver")
    if driver.get("quantity") not in QUANTITIES.get(driver["kind"], ()):
        raise ValueError("driver quantity does not refine its kind")
    if driver["kind"] == "physical_time":
        if driver["unit"] != units["time"]:
            raise ValueError("physical-time driver must use the unit system's time unit")
        selection = driver.get("selection", {})
        indices = np.asarray(selection.get("indices", []))
        if indices.dtype.kind != "i" or len(indices) != len(replay["values"]):
            raise ValueError("selection needs one integer index per stored state")
        if selection.get("rule") == "native_full_orbit_nodes":
            from vaft.data.particle import decode_timebase

            native = decode_timebase(selection["native_timebase"])
            if indices.min() < 0 or indices.max() >= len(native):
                raise ValueError("selection index outside the native timebase")
            selected = native[indices]
        elif selection.get("rule") == "fixed_step_index":
            selected = selection["t0"] + indices.astype(float) * selection["dt"]
        else:
            raise ValueError("unknown physical-time selection rule")
        if not np.array_equal(selected, np.asarray(replay["values"], float)):
            raise ValueError("stored driver values are not the declared integrator nodes")
    trajectories = meta.get("trajectories", {})
    for key in ("full_orbit", "guiding_center"):
        for record in trajectories.get(key) or []:
            if record.get("species") not in ids or not record.get("method"):
                raise ValueError(f"{key} record needs a declared species and method")
            if key == "guiding_center" and record.get("sampling") not in GC_SAMPLINGS:
                raise ValueError("unknown guiding-centre sampling")
    validity = meta.get("validity", {})
    if validity.get("fidelity") not in FIDELITIES or validity.get("static_fields") is not True:
        raise ValueError("validity needs a known fidelity; only static fields are supported")
    for observable in payload.get("observables", []):
        if observable["unit"] not in OBSERVABLE_UNITS:
            raise ValueError(f"observable unit {observable['unit']!r} is outside the interaction vocabulary")
    well = meta.get("stationary_well")
    if well is not None:
        n = len(well.get("s", []))
        if well.get("static") is not True or n < 2 or any(
            len(well.get(k, [])) != n for k in ("B", "U_eff")
        ):
            raise ValueError("stationary well arrays must share one static grid")
    for parameter in meta.get("controls_domain", []):
        if parameter.get("kind") not in ("choice", "range") or type(parameter.get("argument")) is not bool:
            raise ValueError("controls_domain entries are choice/range declarations saying argument")
        if parameter.get("name") not in meta.get("reproduce", {}).get("kwargs", {}):
            raise ValueError("controls_domain names must be keywords of the reproduce call")


def _domain(name, kind, default, *, values=None, low=None, high=None, unit=None):
    entry = {
        "name": name,
        "kind": kind,
        "default": default,
        "unit": unit,
        "unit_declared": unit is not None,
        "scientific": True,
        "argument": False,
    }
    if kind == "choice":
        entry["values"] = values
    else:
        entry.update(min=low, max=high)
    return entry


#: Generator inputs each case is tested to complete over (see the family test).
#: Curvature: below 0.8 rad the faster parallel motion drifts the particle out
#: of the 3 m reference minor radius within the 30 s reference interval.
CASE_DOMAINS = {
    kind: [
        # charge in coulomb; "C" is not yet in the interaction unit vocabulary
        _domain("charge", "choice", 1.0, values=[-1.0, 1.0]),
        _domain("pitch_angle", "range", 1.1, low=low, high=1.5, unit="rad"),
    ]
    for kind, low in (("gyration", 0.4), ("grad_b_drift", 0.4), ("curvature_drift", 0.8))
}


def _straight_field_lines(field, origin, positions, projection):
    """Field lines of a straight-field reference through the GC start, or none."""
    if projection == "perpendicular" or not (
        field.provenance.get("geometry") == "uniform"
        or field.name == "divergence-free slab gradient"
    ):
        return []
    b = field.magnetic(origin)
    b = b / np.linalg.norm(b)
    transverse = np.cross(b, np.eye(3)[np.argmin(np.abs(b))])
    transverse /= np.linalg.norm(transverse)
    along = (positions - origin) @ b
    s = np.array([along.min() - 1.0, along.max() + 1.0])
    return [
        origin + offset * transverse + s[:, None] * b for offset in (-1.0, 0.0, 1.0)
    ]


def _toroidal_field_lines(field, gc):
    """Arcs of the vacuum toroidal field through the first and last GC heights."""
    if field.provenance.get("R0_m") is None:
        return []
    phi = np.arctan2(gc[:, 1], gc[:, 0])
    angle = np.linspace(phi.min() - 0.15, phi.max() + 0.15, 90)
    lines = []
    for point in (gc[0], gc[-1]):
        R = np.hypot(point[0], point[1])
        lines.append(
            np.column_stack([R * np.cos(angle), R * np.sin(angle), np.full(len(angle), point[2])])
        )
    return lines


def case_replay(recipe):
    """Replay v1 payload of a matched Lorentz/GC reference case in unit-SI.

    States are native Boris nodes; the GC at each state is the DOP853 dense
    output of the same integration as the reference GC trace. Trails are
    static; markers and the gyroradius arrow move.
    """
    from vaft.data.particle import encode_timebase
    from vaft.process.particle import (
        analyze_particle_orbit,
        particle_motion_case,
        sample_guiding_center,
    )

    from ._particle_states import _project
    from ._replay import scene_payload

    case, projection = recipe["case"], recipe["parameters"]["projection"]
    comparison = particle_motion_case(case)
    full, gc = comparison.full, comparison.guiding_center
    if full.termination != "completed" or gc.termination != "completed":
        raise ValueError(f"{case}: reference traces must complete")
    indices = np.unique(np.rint(np.linspace(0, len(full.time) - 1, recipe["states"])).astype(int))
    times = full.time[indices]
    gm = gc.metadata
    sampled = sample_guiding_center(
        gc.charge, gc.mass, gc.position[0], gc.p_parallel[0], gc.mu, gc.field,
        time=times, dt=gm["max_step_s"], rtol=gm["rtol"], atol=gm["atol"],
    )
    if len(sampled.time) != len(times) or sampled.metadata["native_step_time_s"] != gc.time.tolist():
        raise ValueError(f"{case}: GC sampling must reuse the reference GC integration")
    diagnostics = analyze_particle_orbit(full)

    lines = _straight_field_lines(
        full.field, gc.position[0], full.position, projection
    ) + _toroidal_field_lines(full.field, sampled.position)
    points = np.vstack([_project(full.position, projection), *[_project(l, projection) for l in lines]])
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    scale = min(9 / max(float(high[0] - low[0]), 1e-9), 5 / max(float(high[1] - low[1]), 1e-9))

    def screen(x):
        return (_project(np.asarray(x), projection) - center) * scale

    static = [Polyline.of(screen(l), "surface", role="field_line") for l in lines]
    static += [
        Polyline.of(screen(full.position), "orbit ion", role="particle_trail"),
        Polyline.of(screen(sampled.position), "guiding centre", role="gc_trail"),
    ]
    scenes = []
    for i, index in enumerate(indices):
        particle, centre = screen(full.position[index]), screen(sampled.position[i])
        scenes.append(Scene(tuple(static + [
            Arrow(tuple(centre), tuple(particle), "vector", role="gyroradius"),
            Marker(tuple(particle), "o", "orbit ion", role="particle_marker"),
            Marker(tuple(centre), "x", "guiding centre", role="gc_marker"),
        ])))
    separation = np.linalg.norm(
        diagnostics["guiding_center_estimate"][indices] - sampled.position, axis=1
    )
    observables = [
        {"name": "|B| at the particle", "unit": "T", "values": diagnostics["B_magnitude"][indices].tolist()},
        {"name": "Energy residual (Lorentz orbit)", "unit": "1", "values": diagnostics["energy_residual"][indices].tolist()},
        {"name": "μ residual (Lorentz orbit)", "unit": "1", "values": diagnostics["mu_residual"][indices].tolist()},
        {"name": "Local centre to GC separation", "unit": "m", "values": separation.tolist()},
    ]
    fm, cm = full.metadata, comparison.metadata
    meta = {
        "schema": SCHEMA,
        "units": {"system": "unit_si", "time": "s", "length": "m"},
        "species": [{"id": "particle", "label": "illustrative SI particle",
                     "charge_C": float(full.charge), "mass_kg": float(full.mass)}],
        "field": full.field.metadata(),
        "driver": {
            **recipe["driver"], "quantity": "time",
            "selection": {
                "rule": "native_full_orbit_nodes",
                "native_timebase": encode_timebase(full.time, dt=fm["dt_s"], end=fm["requested_end_s"]),
                "indices": indices.tolist(),
            },
        },
        "trajectories": {
            "full_orbit": [{"species": "particle", "method": fm["method"], "dt": fm["dt_s"],
                            "termination": full.termination, "time_staggering": fm["time_staggering"]}],
            "guiding_center": [{"species": "particle", "method": "DOP853", "sampling": "dop853_dense_output",
                                "max_step": gm["max_step_s"], "rtol": gm["rtol"], "atol": gm["atol"],
                                "approximation": gm["approximation"], "mu_status": gm["mu_status"],
                                "termination": sampled.termination}],
            "initialization": cm["initialization"],
        },
        "validity": {
            "fidelity": "native_boris_gc",
            "regime": "nonrelativistic collisionless motion; weak-flow Hamiltonian GC",
            "static_fields": True,
            "rho_over_L_B_max": cm["rho_over_L_B_max"],
            "parallel_curvature_ordering_max": cm["parallel_curvature_ordering_max"],
            "exb_over_speed_max": cm["exb_over_speed_max"],
            "ordering_warning": cm["ordering_warning"],
            "ordering_threshold": 0.1,
            "notes": cm["error_interpretation"],
        },
        "controls_domain": CASE_DOMAINS[case],
        "reproduce": {
            "callable": "vaft.process.particle.particle_motion_case",
            "kwargs": {"kind": case, "charge": float(full.charge),
                       "pitch_angle": cm["resolved_parameters"]["pitch_angle_rad"]},
        },
    }
    return scene_payload(
        recipe["builder"], recipe["variant"], recipe["driver"], times, scenes,
        parameters={**recipe["parameters"], "trajectory_meta": meta},
        fps=recipe["fps"], observables=observables,
        extra_sources=("vaft/process/particle.py", "vaft/process/particle_fields.py",
                       "vaft/data/particle.py", "vaft/diagram/_particle_replay.py",
                       "vaft/diagram/_particle_states.py"),
    )


def exb_trajectory_meta(model, times, driver):
    """v1 block for the normalized two-species E x B replay; changes no state."""
    p = model.parameters
    return {
        "schema": SCHEMA,
        "units": {"system": "normalized", "time": "normalized time", "length": "normalized length"},
        "species": [
            {"id": "ion", "label": "ion (reduced mass ratio)", "charge": 1.0, "mass": float(p["mass_ratio"])},
            {"id": "electron", "label": "electron", "charge": -1.0, "mass": 1.0},
        ],
        "field": {"name": "uniform crossed E and B", "units": "normalized", "static": True,
                  "E": [p["E"], 0.0, 0.0], "B": [0.0, 0.0, p["B"]]},
        "driver": {
            **driver, "quantity": "time",
            "selection": {"rule": "fixed_step_index", "t0": 0.0, "dt": p["ion_dt"],
                          "indices": list(range(len(times)))},
        },
        "trajectories": {
            "full_orbit": [
                {"species": name, "method": "boris_orbit", "dt": p[f"{name}_dt"], "termination": "completed",
                 "time_staggering": "positions at integer steps"}
                for name in ("ion", "electron")
            ],
            "guiding_center": [
                {"species": name, "method": "exb_drift_velocity", "sampling": "analytic",
                 "approximation": "X0 + v_E t; exact for uniform static fields", "termination": "completed"}
                for name in ("ion", "electron")
            ],
            "initialization": "gyration_offset of the launch state",
        },
        "validity": {
            "fidelity": "analytic_limit",
            "regime": "uniform static crossed fields, v_E below the gyration speed",
            "static_fields": True,
            "rho_over_L_B_max": None,
            "parallel_curvature_ordering_max": None,
            "exb_over_speed_max": None,
            "ordering_warning": False,
            "ordering_threshold": None,
            "notes": "uniform fields: the GC drift is exact; reduced mass ratio for visibility",
        },
        "controls_domain": [
            {"name": "mass_ratio", "kind": "range", "default": float(p["mass_ratio"]), "min": 1.0,
             "max": 20.0, "unit": "1", "unit_declared": True, "scientific": True, "argument": True},
        ],
        "reproduce": {"callable": "vaft.diagram.exb_drift",
                      "kwargs": {"mass_ratio": float(p["mass_ratio"]), "projection": "perpendicular"}},
    }
