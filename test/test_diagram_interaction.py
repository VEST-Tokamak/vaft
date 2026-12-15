"""Interaction contract v2 and its lossless projection of v1 replays (#2488, #2011)."""

import copy

import pytest

from vaft.diagram._interaction import (
    SCHEMA_VERSION,
    InteractionError,
    declarations,
    from_replay_row,
    invocation,
    validate,
)
from vaft.diagram._replay import ROOT, catalog_rows


@pytest.fixture(scope="module")
def rows():
    return catalog_rows(ROOT)


@pytest.fixture
def island(rows):
    return copy.deepcopy(declarations(rows, ROOT)[[r["builder"] for r in rows].index("magnetic_island")])


@pytest.fixture
def exb(rows):
    return copy.deepcopy(declarations(rows, ROOT)[[r["builder"] for r in rows].index("exb_drift")])


def test_v1_rows_project_without_changing_ids_counts_or_units(rows):
    result = declarations(rows, ROOT)
    assert [d["id"] for d in result] == [r["id"] for r in rows]
    for row, declaration in zip(rows, result):
        assert declaration["schema_version"] == SCHEMA_VERSION
        assert declaration["compatibility"]["replay_manifest_version"] == 1
        assert declaration["state"]["count"] == row["count"]
        assert declaration["state"]["unit"] == row["driver"]["unit"]
        assert declaration["state"]["kind"] == row["driver"]["kind"]
        assert declaration["artifact"] == row["artifact"]
        assert declaration["provenance"]["sha256"] == row["sha256"]
        assert declaration["provenance"]["bytes"] == row["bytes"]
        assert declaration == from_replay_row(row, None) | {
            "parameters": declaration["parameters"], "observables": declaration["observables"]
        }
        assert declaration["mode"] == "state_selection"
        assert declaration["execution"] == "stored_states"


def test_scientific_state_and_view_controls_are_separate(island):
    names = {p["name"] for p in island["parameters"]}
    assert island["state"]["name"] == "phase" and "phase" not in names
    assert set(island["view_controls"]) == {"play", "seek", "step", "speed", "enlarge"}
    assert not names & set(island["view_controls"])
    scientific = {p["name"] for p in island["parameters"] if p["scientific"]}
    assert scientific == {"m", "n", "width"}


def test_missing_qualification_is_none_not_false(island):
    assert island["qualification"] is None
    island["qualification"] = {"status": "qualified"}
    with pytest.raises(InteractionError, match="evidence"):
        validate(island)
    island["qualification"] = {"status": "qualified", "evidence": "#2489"}
    validate(island)


def test_undeclared_parameter_units_are_missing_not_dimensionless(island):
    assert all(p["unit"] is None and p["unit_declared"] is False for p in island["parameters"])
    island["parameters"][0]["unit"] = "1"
    with pytest.raises(InteractionError, match="unit_declared"):
        validate(island)


def test_exb_declares_model_inputs_and_observables(exb):
    model = {p["name"]: p for p in exb["parameters"] if not p["argument"]}
    assert {"model.ion_dt", "model.electron_dt"} <= set(model)
    assert [o["unit"] for o in exb["observables"]] == ["normalized length"] * 2
    assert exb["state"]["argument"] is None


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("mode",), "analytic", "no adapter yet"),
        (("mode",), "solver", "unsupported mode"),
        (("execution",), "wasm", "unsupported execution"),
        (("state", "kind"), "fps", "driver kind"),
        (("state", "unit"), "furlong", "unknown state unit"),
        (("state", "interpolation"), "linear", "interpolated"),
        (("state", "count"), 0, "positive integer"),
        (("schema_version",), 1, "schema version"),
        (("id",), "magnetic_island--other", "id must be"),
    ],
)
def test_invalid_declarations_fail_explicitly(island, path, value, message):
    target = island
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(InteractionError, match=message):
        validate(island)


def test_parameter_kinds_are_validated(island):
    island["parameters"].append(
        {"name": "width2", "kind": "range", "min": 0.1, "max": 0.3, "default": 0.5,
         "unit": "1", "unit_declared": True, "scientific": True, "argument": True}
    )
    with pytest.raises(InteractionError, match="outside bounds"):
        validate(island)
    island["parameters"][-1] = {"name": "m2", "kind": "choice", "values": [2, 3], "default": 4,
                                "unit": "1", "unit_declared": True, "scientific": True, "argument": True}
    with pytest.raises(InteractionError, match="choice"):
        validate(island)
    island["parameters"][-1] = {"name": "m", "kind": "fixed", "value": 2, "unit": "1",
                                "unit_declared": True, "scientific": True}
    with pytest.raises(InteractionError, match="duplicate parameter"):
        validate(island)


def test_unknown_or_duplicate_view_controls_fail(island):
    island["view_controls"] = ["play", "play"]
    with pytest.raises(InteractionError, match="view control"):
        validate(island)
    island["view_controls"] = ["rewind"]
    with pytest.raises(InteractionError, match="view control"):
        validate(island)


def test_missing_field_fails(island):
    del island["poster"]
    with pytest.raises(InteractionError, match="missing"):
        validate(island)


def test_state_name_cannot_double_as_parameter_or_control(island):
    island["parameters"].append({"name": "phase", "kind": "fixed", "value": 0.0, "unit": None,
                                 "unit_declared": False, "scientific": True, "argument": True})
    with pytest.raises(InteractionError, match="state must not"):
        validate(island)


def test_range_rejects_booleans(island):
    island["parameters"].append({"name": "w", "kind": "range", "min": False, "max": 1, "default": True,
                                 "unit": "1", "unit_declared": True, "scientific": True, "argument": True})
    with pytest.raises(InteractionError, match="finite"):
        validate(island)


def test_invocations_actually_run(island, exb):
    import vaft
    import vaft.diagram

    assert invocation(island).endswith("phase=...)")
    assert "time" not in invocation(exb) and "model." not in invocation(exb)
    for declaration, state in ((island, 0.5), (exb, None)):
        figure = eval(invocation(declaration, state), {"vaft": vaft})
        assert figure.scene is not None


def test_catalog_carries_interactions_next_to_animations():
    from vaft.diagram.docs_catalog import documentation_snapshot

    snapshot = documentation_snapshot()
    for builder in snapshot["builders"]:
        assert [d["id"] for d in builder["interactions"]] == [a["id"] for a in builder["animations"]]
    assert any(builder["interactions"] for builder in snapshot["builders"])
