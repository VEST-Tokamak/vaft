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

from ._scene import Arrow, Label, Marker, Polyline, Scene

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


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def allowed_units(system):
    """Observable/driver units consistent with one unit system."""
    time, length = UNIT_SYSTEMS[system]
    base = {"1", "rad", "deg", time, length}
    return base | ({"T"} if system != "normalized" else set())


def validate_trajectory_meta(meta, payload):
    """Raise ValueError unless ``meta`` is a consistent v1 block for ``payload``."""
    _require(isinstance(meta, dict) and meta.get("schema") == SCHEMA,
             "unsupported particle trajectory schema")
    units = meta.get("units")
    _require(isinstance(units, dict), "units must be a mapping")
    system = units.get("system")
    _require(system in UNIT_SYSTEMS
             and (units.get("time"), units.get("length")) == UNIT_SYSTEMS[system],
             "unit system and its time/length units disagree")
    species = meta.get("species")
    _require(isinstance(species, list) and species and all(isinstance(s, dict) for s in species),
             "species must be a nonempty list of records")
    ids = [s.get("id") for s in species]
    _require(len(set(ids)) == len(ids), "species ids must be unique")
    for s in species:
        _require(set(s) == _SPECIES_KEYS[system],
                 f"species {s.get('id')!r} keys do not match unit system {system}")
        charge, mass = (s["charge_C"], s["mass_kg"]) if system != "normalized" else (s["charge"], s["mass"])
        _require(_number(charge) and charge != 0 and _number(mass) and mass > 0,
                 "species charge must be nonzero and mass positive, both finite numbers")
        if system == "unit_si":
            _require(abs(charge) == 1.0 and mass == 1.0,
                     "unit_si species are the illustrative q = +-1 C, m = 1 kg particle")
        if system == "physical_si":
            _require(PHYSICAL_SPECIES.get(s["id"]) == (charge, mass),
                     f"physical_si species {s['id']!r} must use the CODATA table")
    field = meta.get("field")
    _require(isinstance(field, dict) and field.get("static") is True, "field must be a static record")
    _require((field.get("units") == "normalized") == (system == "normalized")
             and (system == "normalized" or field.get("units") == "SI"),
             "field units disagree with the unit system")
    driver, replay = meta.get("driver"), payload["driver"]
    _require(isinstance(driver, dict) and all(driver.get(k) == replay.get(k) for k in ("kind", "name", "unit")),
             "trajectory driver disagrees with the replay driver")
    _require(driver.get("quantity") in QUANTITIES.get(driver["kind"], ()),
             "driver quantity does not refine its kind")
    units_ok = allowed_units(system)
    _require(driver["unit"] in units_ok, "driver unit is outside the unit system")
    if driver["kind"] == "physical_time":
        _require(driver["unit"] == units["time"],
                 "physical-time driver must use the unit system's time unit")
        selection = driver.get("selection")
        _require(isinstance(selection, dict), "physical time needs a node selection")
        indices = np.asarray(selection.get("indices", []))
        _require(indices.dtype.kind == "i" and len(indices) == len(replay["values"]),
                 "selection needs one integer index per stored state")
        if selection.get("rule") == "native_full_orbit_nodes":
            from vaft.data.particle import decode_timebase

            native = decode_timebase(selection["native_timebase"])
            _require(indices.min() >= 0 and indices.max() < len(native),
                     "selection index outside the native timebase")
            selected = native[indices]
        elif selection.get("rule") == "fixed_step_index":
            _require(_number(selection.get("t0")) and _number(selection.get("dt")),
                     "fixed_step_index needs numeric t0 and dt")
            selected = selection["t0"] + indices.astype(float) * selection["dt"]
        else:
            raise ValueError("unknown physical-time selection rule")
        _require(np.array_equal(selected, np.asarray(replay["values"], float)),
                 "stored driver values are not the declared integrator nodes")
    trajectories = meta.get("trajectories")
    _require(isinstance(trajectories, dict), "trajectories must be a mapping")
    validity = meta.get("validity")
    _require(isinstance(validity, dict) and validity.get("fidelity") in FIDELITIES
             and validity.get("static_fields") is True,
             "validity needs a known fidelity; only static fields are supported")
    # Each fidelity names how the GC states were obtained.
    samplings = {"analytic_limit": {"analytic"},
                 "native_boris_gc": {"dop853_dense_output", "native"},
                 "external_solver": {"native"}}[validity["fidelity"]]
    for key in ("full_orbit", "guiding_center"):
        records = trajectories.get(key)
        _require(isinstance(records, list) and sorted(r.get("species") for r in records) == sorted(ids),
                 f"{key} needs exactly one record per declared species")
        for record in records:
            _require(bool(record.get("method")) and bool(record.get("termination")),
                     f"{key} record needs a method and termination")
            if key == "guiding_center":
                _require(record.get("sampling") in GC_SAMPLINGS, "unknown guiding-centre sampling")
                _require(record["sampling"] in samplings, "GC sampling disagrees with the fidelity")
    for observable in payload.get("observables", []):
        _require(observable["unit"] in units_ok,
                 f"observable unit {observable['unit']!r} is outside the {system} unit vocabulary")
    well = meta.get("stationary_well")
    if well is not None:
        _require(isinstance(well, dict), "stationary well must be a mapping")
        n = len(well.get("s", []))
        _require(well.get("static") is True and n >= 2
                 and all(len(well.get(k, [])) == n for k in ("B", "U_eff")),
                 "stationary well arrays must share one static grid")
    domain = meta.get("controls_domain", [])
    _require(isinstance(domain, list), "controls_domain must be a list")
    kwargs = (meta.get("reproduce") or {}).get("kwargs", {})
    for parameter in domain:
        _require(isinstance(parameter, dict) and parameter.get("kind") in ("choice", "range")
                 and type(parameter.get("argument")) is bool,
                 "controls_domain entries are choice/range declarations saying argument")
        _require(parameter.get("name") in kwargs,
                 "controls_domain names must be keywords of the reproduce call")
        _require(parameter.get("unit_declared") is (parameter.get("unit") is not None),
                 "controls_domain unit_declared disagrees with unit")
        if parameter["kind"] == "choice":
            _require(isinstance(parameter.get("values"), list) and parameter.get("default") in parameter["values"],
                     "choice default must be one of its values")
        else:
            low, high, default = (parameter.get(k) for k in ("min", "max", "default"))
            _require(all(_number(v) for v in (low, high, default)) and low <= default <= high,
                     "range needs finite min <= default <= max")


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
    phi = np.unwrap(np.arctan2(gc[:, 1], gc[:, 0]))
    angle = np.linspace(phi.min() - 0.15, phi.max() + 0.15, 90)
    lines = []
    for point in (gc[0], gc[-1]):
        R = np.hypot(point[0], point[1])
        lines.append(
            np.column_stack([R * np.cos(angle), R * np.sin(angle), np.full(len(angle), point[2])])
        )
    return lines


_AXES = ("x", "y", "z")
#: Frame proportions as fractions of the scene's larger side, identical in
#: every replay: arrow length, and label character advance (player: FRAME_FONT).
FRAME_LENGTH = 0.13
FRAME_CHAR = 0.024


def _cylindrical_origin(field, gc):
    """Z axis (R = 0) and the origin O at the last GC height, for toroidal fields.

    ``major_radius`` (O to the last GC point) bounds the scene; the replay
    draws the origin-to-GC line per state.
    """
    if field.provenance.get("R0_m") is None:
        return {}
    end = gc[-1]
    z = np.array([gc[:, 2].min() - 0.8, gc[:, 2].max() + 0.8])
    return {
        "symmetry_axis": np.column_stack([[0.0, 0.0], [0.0, 0.0], z]),
        "major_radius": np.array([[0.0, 0.0, end[2]], end]),
    }


def _direction_tex(vector):
    """``+\\hat{\\mathbf{z}}`` for an axis-aligned direction, else rounded components."""
    unit = np.asarray(vector, float) / np.linalg.norm(vector)
    axis = int(np.argmax(np.abs(unit)))
    if abs(unit[axis]) > 1 - 1e-9:
        return f"{'+' if unit[axis] > 0 else '-'}\\hat{{\\mathbf{{{_AXES[axis]}}}}}"
    return "(" + ", ".join(f"{c:.2f}" for c in unit) + ")"


def _frame_basis(case, X):
    """Coordinate axes at ``X``: cylindrical (R, φ, Z) for the toroidal
    curvature reference, Cartesian (x, y, z) otherwise."""
    if case == "curvature_drift":
        phi = float(np.arctan2(X[1], X[0]))
        return {"R": np.array([np.cos(phi), np.sin(phi), 0.0]),
                "φ": np.array([-np.sin(phi), np.cos(phi), 0.0]),
                "Z": np.array([0.0, 0.0, 1.0])}
    return dict(zip(_AXES, np.eye(3)))


def _frame(basis, directions, projection, origin, length, char):
    """One coordinate frame whose axis labels also name the physical directions.

    ``directions``: role -> (3-vector, label). A physical direction within
    about 8° of an axis is written on that axis ("z ∥ B", "φ ∥ −B") and takes
    its colour; any other is drawn as its own arrow from the same origin. An
    axis seen end-on is one glyph (⊙ towards the viewer, ⊗ away).
    Returns (items, bbox) with ``bbox`` an estimate of the drawn extent [cm].
    """
    from ._particle_states import _project
    from ._projection import camera

    view = np.array([0.0, 0.0, 1.0]) if projection == "perpendicular" else camera()[0]
    origin = np.asarray(origin, float)
    rows = {f"axis_{name}": [axis, name, None] for name, axis in basis.items()}
    for role, (vector, label) in directions.items():
        unit = np.asarray(vector, float) / np.linalg.norm(vector)
        for row in rows.values():
            cosine = float(unit @ row[0])
            if abs(cosine) > 0.99:
                row[1] += f" ∥ {'' if cosine > 0 else '−'}{label}"
                row[2] = row[2] or role
                break
        else:
            rows[role] = [unit, label, role]
    items, extent = [], [origin]
    for axis_role, (unit, text, role) in rows.items():
        style = "frame" if role else "axis"
        role = role or axis_role
        flat = _project(unit, projection) - _project(np.zeros(3), projection)
        size = float(np.linalg.norm(flat))
        width = char * len(text)
        if size < 0.25:
            glyph = "⊙" if float(unit @ view) > 0 else "⊗"
            at = origin + [0.1 * length, -0.35 * length]
            items.append(Label(tuple(at), f"{glyph} {text}", f"{style} label", anchor="west", role=role))
            extent += [at + [width + 2 * char, char], at - [0, char]]
            continue
        tip = origin + length * flat / size
        at = tip + 0.25 * length * flat / size
        # Labels grow away from the origin, so neighbouring axes never collide.
        side = flat[0] / size
        anchor = "east" if side < -0.2 else "west"
        left = width if anchor == "east" else 0.0
        items.append(Arrow(tuple(origin), tuple(tip), style, role=role))
        items.append(Label(tuple(at), text, f"{style} label", anchor=anchor, role=role))
        extent += [tip, at + [width - left, char], at - [left, char]]
    extent = np.asarray(extent)
    return items, (extent.min(axis=0), extent.max(axis=0))


_VIEWS = {
    "3d": "3-D view: fixed oblique camera (azimuth -62°, elevation 26°)",
    "perpendicular": "projection on the \\((x, y)\\) plane: \\(\\hat{\\mathbf{z}}\\) points out of the page",
}
#: The one formula drawn inside each figure.
_HEADLINES = {
    "gyration": "gyrofrequency",
    "grad_b_drift": "grad_b_drift_velocity",
    "curvature_drift": "curvature_drift_velocity",
}
#: Display names for the canonical formulas shown in the Equations toggle.
_EQUATION_LABELS = {
    "gyrofrequency": "Gyrofrequency",
    "larmor_radius": "Larmor radius",
    "grad_b_drift_velocity": "∇B drift velocity",
    "curvature_drift_velocity": "Curvature drift velocity",
    "exb_drift_velocity": "E×B drift velocity",
}
_UNIT_SUFFIX = (("_V_per_m", "V/m"), ("_T", "T"), ("_m", "m"))


def _local_directions(case, field, q, m, X, v_perp, v_par):
    """Local B, gradient/curvature and drift directions at ``X``.

    Drifts are the canonical formulas evaluated on the actual field.
    Returns (role -> (vector, label), drift vector or None).
    """
    from vaft.formula.particle import curvature_drift_velocity, grad_b_drift_velocity

    B = field.magnetic(X)
    b = B / np.linalg.norm(B)
    grad, curl, _, _ = field.derivatives(X)
    directions = {"b_direction": (b, "B")}
    drift = None
    if case == "grad_b_drift":
        directions["grad_b_direction"] = (grad, "∇|B|")
        drift = grad_b_drift_velocity(q, m, v_perp, B, grad)
        directions["drift_direction"] = (drift, "v∇B")
    elif case == "curvature_drift":
        kappa = -np.cross(b, curl)
        directions["curvature_direction"] = (-kappa / float(kappa @ kappa), "Rc")
        drift = curvature_drift_velocity(q, m, v_par, B, directions["curvature_direction"][0])
        directions["drift_direction"] = (drift, "vR")
    return directions, drift


def _tex_number(value):
    """``value`` as TeX: plain for moderate magnitudes, ``a\\times10^{n}`` otherwise."""
    value = float(value)
    if value == 0 or 1e-2 <= abs(value) < 1e4:
        return f"{value:g}"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = float(f"{value / 10.0**exponent:.3g}")
    if abs(mantissa) >= 10:  # rounding carried into the next decade
        mantissa, exponent = mantissa / 10, exponent + 1
    head = "" if mantissa == 1 else ("-" if mantissa == -1 else f"{mantissa:g}\\times")
    return f"{head}10^{{{exponent}}}"


def _field_parameters(field):
    """``name = value unit`` TeX items from a field's unit-suffixed provenance."""
    items = []
    for key, value in field.provenance.items():
        for suffix, unit in _UNIT_SUFFIX:
            if key.endswith(suffix):
                name = key[: -len(suffix)].replace("_", " ")
                if isinstance(value, (list, tuple)):
                    shown = "(" + ", ".join(_tex_number(v) for v in value) + ")"
                else:
                    shown = _tex_number(value)
                if len(name) == 1 and isinstance(value, (list, tuple)):
                    items.append(f"\\(\\mathbf{{{name}}} = {shown}\\,\\mathrm{{{unit}}}\\)")
                elif len(name) == 1:
                    items.append(f"\\({name} = {shown}\\,\\mathrm{{{unit}}}\\)")
                elif " " not in name and len(name) <= 3 and name[1:].isdigit():
                    items.append(f"\\({name[0]}_{{{name[1:]}}} = {shown}\\,\\mathrm{{{unit}}}\\)")
                else:
                    items.append(f"{name} \\(= {shown}\\,\\mathrm{{{unit}}}\\)")
                break
    return items


def _panel(case, comparison, diagnostics, sampled, projection, states):
    """Toggled side-panel text: equations, conventions and resolved parameters.

    Directions are evaluated at the GC start and must agree with the
    integrated GC displacement.
    """
    import vaft.formula.particle as formula

    from ._equations import formula_equation

    full, gc = comparison.full, comparison.guiding_center
    field, q, m = full.field, full.charge, full.mass
    X = sampled.position[0]
    directions, drift = _local_directions(
        case, field, q, m, X, float(diagnostics["v_perp"][0]), float(diagnostics["v_parallel"][0])
    )
    b = directions["b_direction"][0]
    sign = "\\(q > 0\\)" if q > 0 else "\\(q < 0\\)"
    conventions = [
        "Right-handed Cartesian \\((x, y, z)\\), SI units.",
        _VIEWS[projection] + ".",
        f"At the start: \\(\\hat{{\\mathbf{{b}}}} = {_direction_tex(b)}\\).",
        "Upper-left frame: the "
        + ("cylindrical \\((R, \\phi, Z)\\)" if case == "curvature_drift" else "\\((x, y, z)\\)")
        + " axes at the final guiding centre; \\(\\parallel\\) on an axis names the field, gradient, "
        "curvature or drift direction along it.",
    ]
    names = ["gyrofrequency", "larmor_radius"]
    if case == "grad_b_drift":
        grad = directions["grad_b_direction"][0]
        conventions.append(f"\\(\\nabla|\\mathbf{{B}}| \\parallel {_direction_tex(grad)}\\); "
                           f"{sign}: \\(\\mathbf{{v}}_{{\\nabla B}} \\parallel {_direction_tex(drift)}\\).")
        names.append("grad_b_drift_velocity")
    elif case == "curvature_drift":
        R_c = directions["curvature_direction"][0]
        phi = np.arctan2(X[1], X[0])
        along_phi = float(b @ [-np.sin(phi), np.cos(phi), 0.0])
        conventions += [
            "Toroidal angle \\(\\phi = \\operatorname{atan2}(y, x)\\), counter-clockwise seen "
            "from \\(+z\\) (the IMAS direction); here \\(\\mathbf{B} \\parallel "
            + ("+" if along_phi > 0 else "-") + "\\hat{\\phi}\\).",
            f"\\(\\mathbf{{R}}_c \\parallel {_direction_tex(R_c)}\\) (outward from the centre of curvature); "
            f"{sign}: \\(\\mathbf{{v}}_R \\parallel {_direction_tex(drift)}\\).",
        ]
        names.append("curvature_drift_velocity")
    else:
        # Sense measured from the integrated orbit: angular momentum about b.
        spin = float(np.cross(full.position[0] - X, full.velocity[0]) @ b)
        conventions.append(f"{sign}: gyration is "
                           + ("clockwise" if spin < 0 else "counter-clockwise")
                           + " seen with \\(\\mathbf{B}\\) pointing towards the viewer.")
    if drift is not None:
        moved = sampled.position[-1] - X
        if float(np.asarray(drift) @ moved) <= 0:
            raise ValueError(f"{case}: drift formula direction disagrees with the integrated GC")
    rp, fm, gm, cm = comparison.metadata["resolved_parameters"], full.metadata, gc.metadata, comparison.metadata
    # Each evaluated ordering parameter is listed, so a raised warning is
    # attributable to the one that crossed the threshold.
    orderings = [
        (r"\rho/L_B", cm["rho_over_L_B_max"]),
        (r"\rho/R_c", cm["parallel_curvature_ordering_max"]),
        (r"|\mathbf{v}_E|/v", cm["exb_over_speed_max"]),
    ]
    shown = [f"\\({tex} = {_tex_number(float(f'{value:.3g}'))}\\)" for tex, value in orderings if value is not None]
    parameters = [
        f"Illustrative particle: \\(q = {q:+g}\\,\\mathrm{{C}}\\), \\(m = {m:g}\\,\\mathrm{{kg}}\\).",
        f"Launch: speed \\(v = {rp['speed_m_s']:g}\\,\\mathrm{{m/s}}\\), pitch angle "
        f"\\(\\theta = {rp['pitch_angle_rad']:g}\\,\\mathrm{{rad}}\\).",
        f"Field: {field.name}; " + ", ".join(_field_parameters(field)) + ".",
        f"Lorentz orbit: centred Boris, \\(\\Delta t = {fm['dt_s']:g}\\,\\mathrm{{s}}\\), "
        f"{len(full.time)} stored nodes over \\({rp['duration_s']:g}\\,\\mathrm{{s}}\\).",
        f"Guiding centre: DOP853, max step \\({gm['max_step_s']:g}\\,\\mathrm{{s}}\\), "
        f"rtol \\({_tex_number(gm['rtol'])}\\), atol \\({_tex_number(gm['atol'])}\\); dense output at the stored times.",
        f"Stored states: {states}. Ordering maxima: " + (", ".join(shown) or "not evaluated")
        + ("; warning raised (threshold 0.1)." if cm["ordering_warning"] else "."),
    ]
    return {
        "headline": formula_equation(getattr(formula, _HEADLINES[case])),
        "equations": [{"label": _EQUATION_LABELS[n], "tex": formula_equation(getattr(formula, n))} for n in names],
        "conventions": conventions,
        "parameters": parameters,
    }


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
    # The toroidal reference also shows its origin: the symmetry (Z) axis at
    # R = 0 and the major radius to the final guiding centre.
    origin = _cylindrical_origin(full.field, sampled.position)
    points = np.vstack([_project(full.position, projection),
                        *[_project(l, projection) for l in lines + list(origin.values())]])
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    scale = min(9 / max(float(high[0] - low[0]), 1e-9), 5 / max(float(high[1] - low[1]), 1e-9))

    def screen(x):
        return (_project(np.asarray(x), projection) - center) * scale

    panel = _panel(case, comparison, diagnostics, sampled, projection, len(indices))
    # Trails are transformed once; markers index these arrays, so a marker is
    # bitwise a trail point on every platform (a separate per-point projection
    # can differ in the last bits where BLAS sums in another order).
    trail_screen, gc_screen = screen(full.position), screen(sampled.position)
    low_screen = trail_screen.min(axis=0)
    # The player colours by sign: "ion" red for positive, "electron" blue for
    # negative charge; the unit-SI particle is neither species.
    style = "orbit ion" if full.charge > 0 else "orbit electron"
    static = [Polyline.of(screen(l), "surface", role="field_line") for l in lines]
    static += [Polyline.of(screen(origin["symmetry_axis"]), "guide", role="symmetry_axis")] if origin else []
    if origin:
        centre = screen(origin["major_radius"][0])
        static.append(Marker(tuple(centre), ".", "guide", role="symmetry_axis"))
        static.append(Label(tuple(centre + [0.15, -0.25]), "O (R = 0)", "axis label", anchor="west",
                            role="symmetry_axis"))
    points_3d = np.vstack([full.position, *lines, *origin.values()])
    static += [
        Polyline.of(trail_screen, style, role="particle_trail"),
        Polyline.of(gc_screen, "guiding centre", role="gc_trail"),
    ]
    high_screen = trail_screen.max(axis=0)
    # One frame at the final guiding centre: coordinate axes whose labels also
    # name the parallel physical directions. It sits top-left, under the
    # figure's equation and clear of the orbit.
    end = len(indices) - 1
    local, _ = _local_directions(
        case, full.field, full.charge, full.mass, sampled.position[end],
        float(diagnostics["v_perp"][indices[end]]), float(diagnostics["v_parallel"][indices[end]]),
    )
    basis = _frame_basis(case, sampled.position[end])
    scene_low = screen(points_3d).min(axis=0)
    scene_high = screen(points_3d).max(axis=0)
    # The frame is a fixed fraction of the scene's larger side, which itself
    # may include the frame: a few fixed-point steps settle it.
    span = scene_high - scene_low
    size = float(span.max())
    for _ in range(8):
        _, (low, high) = _frame(basis, local, projection, (0.0, 0.0), FRAME_LENGTH * size, FRAME_CHAR * size)
        size = max(float(span[0]) + 0.04 * size + float(high[0] - low[0]), float(span[1]))
    length, char = FRAME_LENGTH * size, FRAME_CHAR * size
    _, (low, high) = _frame(basis, local, projection, (0.0, 0.0), length, char)
    frame_origin = (scene_low[0] - 0.04 * size - high[0], scene_high[1] - high[1])
    static += _frame(basis, local, projection, frame_origin, length, char)[0]
    scenes = []
    for i, index in enumerate(indices):
        particle, centre = trail_screen[index], gc_screen[i]
        # Toroidal reference: the line from the origin O to the moving guiding centre.
        radius = [Polyline.of(np.array([screen(origin["major_radius"][0]), centre]), "radius",
                              role="gc_radius")] if origin else []
        scenes.append(Scene(tuple(static + radius + [
            Arrow(tuple(centre), tuple(particle), "vector", role="gyroradius"),
            Marker(tuple(particle), "o", style, role="particle_marker"),
            Marker(tuple(centre), "x", "guiding centre", role="gc_marker"),
        ])))
    separation = np.linalg.norm(
        diagnostics["guiding_center_estimate"][indices] - sampled.position, axis=1
    )
    if full.field.E is not None:
        # The energy symbol below takes the reference scale as max K (no potential).
        raise ValueError(f"{case}: energy residual symbol assumes an electrostatic-free field")
    # ``symbol`` is display TeX for the player (MathJax); names stay plain text.
    observables = [
        {"name": "Field magnitude at the particle", "symbol": r"|\mathbf{B}(\mathbf{x})|", "unit": "T",
         "values": diagnostics["B_magnitude"][indices].tolist()},
        {"name": "Energy residual, Lorentz orbit", "symbol": r"(E-E_0)/K_{\max}", "unit": "1",
         "values": diagnostics["energy_residual"][indices].tolist()},
        {"name": "Magnetic-moment residual, Lorentz orbit", "symbol": r"(\mu-\mu_0)/\mu_{\max}", "unit": "1",
         "values": diagnostics["mu_residual"][indices].tolist()},
        {"name": "Local centre to GC separation", "symbol": r"|\mathbf{X}_\mathrm{c}-\mathbf{X}_\mathrm{GC}|",
         "unit": "m", "values": separation.tolist()},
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
        fps=recipe["fps"], observables=observables, panel=panel,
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
            # Ion nodes are exact; electron node j = rint(t/electron_dt) is
            # checked equal to each stored time within 1e-12 by the recipe.
            "selection": {"rule": "fixed_step_index", "species": "ion", "t0": 0.0, "dt": p["ion_dt"],
                          "indices": list(range(len(times))),
                          "other_species": "electron nodes coincide within 1e-12 normalized time"},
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


def exb_panel(model):
    """Side panel of the normalized two-species E x B replay."""
    from vaft.formula.particle import exb_drift_velocity, larmor_radius

    from ._equations import formula_equation

    p = model.parameters
    drift = exb_drift_velocity(np.array([p["E"], 0.0, 0.0]), np.array([0.0, 0.0, p["B"]]))
    return {
        "headline": formula_equation(exb_drift_velocity),
        "parameters": [
            f"Ion \\(q = +1\\), \\(m = {p['mass_ratio']:g}\\); electron \\(q = -1\\), \\(m = 1\\) (normalized).",
            f"\\(E_x = {p['E']:g}\\), \\(B_z = {p['B']:g}\\); parallel speed \\({p['v_par']:g}\\).",
            f"Boris steps: ion \\(\\Delta t = {p['ion_dt']:.4g}\\), electron \\(\\Delta t = {p['electron_dt']:.4g}\\); "
            f"duration \\({p['duration']:.4g}\\).",
        ],
        "conventions": [
            "Right-handed \\((x, y, z)\\), normalized units: \\(|q| = 1\\), \\(m_e = 1\\), "
            f"\\(m_i/m_e = {p['mass_ratio']:g}\\) for visibility.",
            "View along \\(\\mathbf{B}\\): \\(\\mathbf{B} \\parallel +\\hat{\\mathbf{z}}\\) out of the page, "
            "\\(\\mathbf{E} \\parallel +\\hat{\\mathbf{x}}\\).",
            f"Both species: \\(\\mathbf{{v}}_E \\parallel {_direction_tex(drift)}\\), independent of charge.",
        ],
        "equations": [
            {"label": _EQUATION_LABELS[f.__name__], "tex": formula_equation(f)}
            for f in (exb_drift_velocity, larmor_radius)
        ],
    }
