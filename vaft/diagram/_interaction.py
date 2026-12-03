"""Typed scientific interaction declarations for documentation diagrams (#2488).

An interactive representation is a *capability of a canonical diagram builder*,
not a new scientific namespace. This module defines the version-2 declaration
that galleries and the shared viewer consume, and a lossless adapter from the
version-1 replay manifest written by :mod:`vaft.diagram._replay`.

The declaration keeps three things apart:

* the **scientific state** a visitor selects (``state``: the ordered driver
  coordinate with its unit) and the scientific inputs that produced it
  (``parameters``, each fixed, a discrete choice or a bounded range);
* **view-only controls** (``view_controls``: playback, seek, step, speed,
  enlarge) that never change the scientific state;
* what is **declared about validity** (``qualification``), so a missing
  qualification is ``None`` and never reads as "qualified".

Nothing is inferred from a builder signature or an ``animation=True`` flag:
every declaration comes from a recipe in ``_replay.RECIPES`` (or, later, an
explicit declaration next to the builder).

Extending to Plot: a ``vaft.plot`` spec would declare the same fields with
``builder`` naming the PlotSpec id; ``vaft.plot`` keeps its public API and
only gains a projection like :func:`from_replay_row`. Not yet in the
contract: parameter constraints and dependent parameters (no pilot needs
them) and orderings other than cyclic phase / increasing others. Modes other than
``state_selection`` are vocabulary only until an adapter and its #2489 parity
evidence exist; :func:`validate` refuses them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

SCHEMA_VERSION = 2

#: How the browser obtains a state. Only ``stored_states`` is implemented:
#: the browser selects exact precomputed states and never interpolates.
MODES = {
    "state_selection": "select exact stored scientific states along one driver",
    "parameter_sweep": "select among explicitly stored parameter combinations",
    "analytic": "evaluate a separately verified closed-form model in the browser",
    "geometry": "inspect geometry (camera, visibility) without changing the model",
}
EXECUTIONS = {"stored_states"}
DRIVER_KINDS = {"phase", "physical_time", "parameter", "process_stage", "iteration"}
ORDERINGS = {"increasing", "decreasing", "cyclic"}
REPRESENTATIONS = {"svg_state", "trajectory_replay", "video"}
VIEW_CONTROLS = {"play", "seek", "step", "speed", "enlarge"}
QUALIFICATION_STATUSES = {"declared", "parity_checked", "qualified"}
#: Units the contract accepts. A dimensionless quantity says ``"1"``.
#: ``None`` means *not declared* (with ``unit_declared: False``) and must
#: never be shown as dimensionless.
UNITS = {
    "1", "rad", "deg", "s", "ms", "m", "T", "A", "V",
    "normalized time", "normalized length",
}

#: The builder keyword that selects one stored state, per variant. Explicit,
#: not read from the signature: ``exb_drift`` states are samples of
#: ``model.orbits`` from ONE call, so no keyword selects them (its ``time``
#: keyword means something else), while ``magnetic_island(phase=...)`` does.
STATE_ARGUMENTS = {
    "magnetic_island--phase_scan": "phase",
    "exb_drift--particle_motion": None,
    # Particle replays (#2004): one call yields every stored state.
    "gyration--uniform_b": None,
    "grad_b_drift--slab": None,
    "curvature_drift--curved": None,
}

_REQUIRED = (
    "schema_version", "id", "builder", "variant", "title", "mode", "execution",
    "representation", "state", "parameters", "view_controls", "poster",
    "artifact", "provenance", "qualification",
)


class InteractionError(ValueError):
    """A declaration that the galleries must refuse rather than guess about."""


def _fixed(name: str, value, *, argument: bool) -> dict:
    return {
        "name": name,
        "kind": "fixed",
        "value": value,
        # v1 recipes declare no parameter units: missing, not dimensionless
        "unit": None,
        "unit_declared": False,
        "scientific": name not in {"labels", "projection"},
        # False: a model input recorded with the states, not a builder keyword
        "argument": argument,
    }


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def from_replay_row(row: Mapping, payload: Mapping | None = None) -> dict:
    """Project one v1 manifest row into a v2 declaration without changing it.

    State count, driver name/kind/unit, artifact, sizes, hashes and IDs are
    copied, never recomputed. v1 states are a stored sequence, so the mode is
    ``state_selection`` and the execution ``stored_states``. With the state
    ``payload`` the recorded model inputs and aligned observables are
    declared too.
    """
    if row["id"] not in STATE_ARGUMENTS:
        raise InteractionError(f"{row['id']}: no declared state argument; add it to STATE_ARGUMENTS")
    driver = dict(row["driver"])
    recorded = dict((payload or {}).get("parameters", {}))
    model = recorded.pop("model", {})
    parameters = [_fixed(k, v, argument=True) for k, v in sorted(row["parameters"].items())]
    parameters += [_fixed(f"model.{k}", v, argument=False) for k, v in sorted(model.items())]
    declaration = {
        "schema_version": SCHEMA_VERSION,
        "id": row["id"],
        "builder": row["builder"],
        "variant": row["variant"],
        "title": row["title"],
        "mode": "state_selection",
        "execution": "stored_states",
        "representation": row["representation"],
        "state": {
            "name": driver["name"],
            "argument": STATE_ARGUMENTS[row["id"]],
            "kind": driver["kind"],
            "unit": driver["unit"],
            "ordering": "cyclic" if driver["kind"] == "phase" else "increasing",
            "count": row["count"],
            "interpolation": row["interpolation"],
        },
        "parameters": parameters,
        "observables": [
            {"name": o["name"], "unit": o["unit"]} for o in (payload or {}).get("observables", [])
        ],
        # the v1 player always plays; v1 listed only its extra capabilities
        "view_controls": ["play", *row["capabilities"]],
        "playback_fps": row["fps"],
        "poster": row["poster"],
        "artifact": row["artifact"],
        "provenance": {
            "recipe_source": row["recipe_source"],
            "generated_commit": row["generated_commit"],
            "sha256": row["sha256"],
            "bytes": row["bytes"],
            "gzip_bytes": row["gzip_bytes"],
            "sources": [dict(source) for source in row["sources"]],
        },
        # no v1 replay carries parity evidence (#2489 owns qualification)
        "qualification": None,
        "compatibility": {"replay_manifest_version": 1, "added_view_controls": ["play"]},
    }
    validate(declaration)
    return declaration


def validate(declaration: Mapping) -> None:
    """Raise :class:`InteractionError` on anything the viewer could misread."""
    missing = [key for key in _REQUIRED if key not in declaration]
    if missing:
        raise InteractionError(f"{declaration.get('id', '?')}: missing {missing}")
    ident = declaration["id"]
    if declaration["schema_version"] != SCHEMA_VERSION:
        raise InteractionError(f"{ident}: unsupported interaction schema version")
    if ident != f"{declaration['builder']}--{declaration['variant']}":
        raise InteractionError(f"{ident}: id must be '<builder>--<variant>'")
    if declaration["mode"] not in MODES:
        raise InteractionError(f"{ident}: unsupported mode {declaration['mode']!r}")
    if declaration["execution"] not in EXECUTIONS:
        raise InteractionError(f"{ident}: unsupported execution {declaration['execution']!r}")
    if declaration["mode"] != "state_selection":
        # declared in the vocabulary, not yet implemented by any adapter
        raise InteractionError(f"{ident}: mode {declaration['mode']!r} has no adapter yet")
    if declaration["representation"] not in REPRESENTATIONS:
        raise InteractionError(f"{ident}: unsupported representation")

    state = declaration["state"]
    if not state.get("name"):
        raise InteractionError(f"{ident}: state needs a name")
    argument = state.get("argument")
    if argument is not None and not (isinstance(argument, str) and argument.isidentifier()):
        raise InteractionError(f"{ident}: state argument must be a keyword or None")
    if state.get("kind") not in DRIVER_KINDS:
        raise InteractionError(f"{ident}: unsupported state driver kind {state.get('kind')!r}")
    if state.get("unit") not in UNITS:
        raise InteractionError(f"{ident}: unknown state unit {state.get('unit')!r}")
    if state.get("ordering") not in ORDERINGS:
        raise InteractionError(f"{ident}: unsupported state ordering")
    count = state.get("count")
    if type(count) is not int or count < 1:
        raise InteractionError(f"{ident}: state count must be a positive integer")
    if state.get("interpolation") != "none":
        raise InteractionError(f"{ident}: stored states must not be interpolated")

    names = set()
    for parameter in declaration["parameters"]:
        name = parameter.get("name")
        if not name or name in names:
            raise InteractionError(f"{ident}: missing or duplicate parameter {name!r}")
        names.add(name)
        if parameter.get("unit") is not None and parameter["unit"] not in UNITS:
            raise InteractionError(f"{ident}: unknown unit for parameter {name!r}")
        kind = parameter.get("kind")
        if kind == "fixed":
            if "value" not in parameter:
                raise InteractionError(f"{ident}: fixed parameter {name!r} has no value")
        elif kind == "choice":
            values = parameter.get("values")
            if not values or parameter.get("default") not in values:
                raise InteractionError(f"{ident}: choice {name!r} needs values containing its default")
        elif kind == "range":
            low, high, default = (parameter.get(k) for k in ("min", "max", "default"))
            if not all(_number(v) for v in (low, high, default)):
                raise InteractionError(f"{ident}: range {name!r} needs finite min/max/default")
            if not low <= default <= high:
                raise InteractionError(f"{ident}: range {name!r} default outside bounds")
        else:
            raise InteractionError(f"{ident}: unsupported parameter kind {kind!r}")
        if type(parameter.get("scientific")) is not bool or type(parameter.get("argument")) is not bool:
            raise InteractionError(f"{ident}: parameter {name!r} must say scientific and argument")
        if parameter.get("unit_declared") is not (parameter.get("unit") is not None):
            raise InteractionError(f"{ident}: parameter {name!r} unit_declared disagrees with unit")
    if {state["name"], argument} & names:
        raise InteractionError(f"{ident}: the state must not also be a parameter")
    for observable in declaration.get("observables", []):
        if not observable.get("name") or observable.get("unit") not in UNITS:
            raise InteractionError(f"{ident}: observable needs a name and a known unit")

    controls = declaration["view_controls"]
    if len(set(controls)) != len(controls) or not set(controls) <= VIEW_CONTROLS:
        raise InteractionError(f"{ident}: unknown or duplicate view control")
    if set(controls) & (names | {state["name"]}):
        raise InteractionError(f"{ident}: a view control must not share a scientific parameter name")

    qualification = declaration["qualification"]
    if qualification is not None and (
        qualification.get("status") not in QUALIFICATION_STATUSES or not qualification.get("evidence")
    ):
        raise InteractionError(f"{ident}: qualification needs a known status and evidence")


def invocation(declaration: Mapping, state=None) -> str:
    """The reproducible Python call for the declared builder inputs.

    Only parameters with ``argument: True`` are keywords. When the variant
    declares a state argument, ``state`` (default ``...``) fills it; when it
    does not, the one call yields every stored state.
    """
    arguments = [
        f"{p['name']}={p['value' if p['kind'] == 'fixed' else 'default']!r}"
        for p in declaration["parameters"]
        if p["argument"]
    ]
    keyword = declaration["state"]["argument"]
    if keyword is not None:
        arguments.append(f"{keyword}={'...' if state is None else repr(state)}")
    return f"vaft.diagram.{declaration['builder']}({', '.join(arguments)})"


def declarations(rows, root: str | Path | None = None) -> list[dict]:
    """v2 declarations for v1 manifest rows, IDs unique and order preserved.

    With ``root`` (the repository), each row's stored state file is read for
    its model inputs and observables; ``catalog_rows`` has already verified it.
    """
    result = []
    for row in rows:
        payload = None
        if root is not None:
            payload = json.loads((Path(root) / "docs" / row["artifact"]).read_text(encoding="utf-8"))
        result.append(from_replay_row(row, payload))
    if len({d["id"] for d in result}) != len(result):
        raise InteractionError("duplicate interaction id")
    return result
