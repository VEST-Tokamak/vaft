"""MCP Phase 2: datasets by shot or artifact, equilibrium summaries, campaign atlas tables.

The atlas tests build a miniature atlas in each lane's own schema format --
JSON Schema (K, Z, D), the transport ``columns`` map (T), the stability
``column_dictionary`` with ``{t}/{r}/{s}`` patterns (N, version 1 spellings
and version 2) and MANIFEST units (V) -- because the real one lives on
vestserver.  Dataset tests read the packaged shot 39915 and compare with a
direct call to the API the tool wraps.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from vaft.mcp import _atlas, _source
from vaft.mcp import _tools as tools


def _json(result):
    return json.loads(json.dumps(result, allow_nan=False))


# -- a miniature campaign atlas ------------------------------------------------------


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _json_schema(columns):
    return json.dumps({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
                       "properties": {c: {"type": ["string", "null"], "description": d} for c, d in columns.items()}})


@pytest.fixture
def atlas(tmp_path, monkeypatch):
    root = tmp_path / "atlas"
    _write(root, "v1/state.csv",
           "contract_version,shot,time_efit_s,efit_lineage,efit_quality,r_w,q95\n"
           "1,39915,0.319,magnetics,good,1.1,6.6\n"
           "1,39915,0.32,magnetics,admissible,1.4,6.3\n"
           "1,39915,0.32,electron_kinetic,admissible,1.2,6.2\n"
           "1,42929,0.3,magnetics,good,,5.0\n")
    _write(root, "v1/schema/state.schema.json",
           _json_schema({"shot": "VEST shot number", "r_w": "stored-energy ratio", "q95": "edge safety factor"}))
    _write(root, "v1/MANIFEST.json", json.dumps({
        "contract_version": "1", "generated_at": "2026-10-01T00:00:00Z", "vaft_git": "abc123",
        "command": ["build_state.py", "--out", "/home/someone/secret/place"]}))
    _write(root, "transport/atlas.csv",
           "shot,time_efit_s,efit_lineage,r_over_a,efit_quality,tglf_config,qe_gb\n"
           "39915,0.319,magnetics,0.3,good,tglf-sat3-em-bper,1.5\n"
           "39915,0.319,magnetics,0.5,good,tglf-sat3-em-bper,2.5\n")
    _write(root, "transport/schema.json", json.dumps({
        "description": "TGLF atlas", "columns": {
            "qe_gb": {"unit": "gB", "category": "tglf_predicted", "definition": "electron heat flux"}}}))
    _write(root, "transport_sensitivity/sensitivity.csv",
           "shot,time_efit_s,efit_lineage,r_over_a,tglf_config,q_tot_gb\n"
           "39915,0.319,magnetics,0.5,tglf-sat0-es,1.0\n"
           "39915,0.319,magnetics,0.5,tglf-sat3-es,5.0\n")
    _write(root, "transport_sensitivity/sensitivity_pairs.csv",
           "shot,time_efit_s,efit_lineage,r_over_a,q_tot_gb_sat_spread_es\n"
           "39915,0.319,magnetics,0.3,0.4\n39915,0.319,magnetics,0.5,1.3\n39915,0.32,magnetics,0.5,\n")
    _write(root, "transport_sensitivity/schema.json", json.dumps({
        "columns": {}, "pair_columns": {"q_tot_gb_sat_spread_es": {"unit": "-", "definition": "SAT spread"}}}))
    # Lane N, atlas version 1: the pre-contract spellings.
    _write(root, "stability/atlas_n.csv",
           "shot,time_efit_s,efit_lineage,efit_label,n_tor,dcon_full_256_W_t,ideal_stable_full_edge,atlas_version,"
           "slice_dir\n"
           "39915,0.319,magnetics-only,good,1,0.5,True,1,/home/someone/batch/39915_0.319\n"
           "39915,0.319,magnetics-only,good,2,-0.2,False,1,/home/someone/batch/39915_0.319\n"
           "39915,0.32,electron-kinetic,admissible,1,-0.1,False,1,/home/someone/batch/39915_0.32\n")
    _write(root, "stability/atlas_surfaces.csv",
           "shot,time_efit_s,efit_lineage,efit_label,n_tor,solver,m,delta_prime\n"
           "39915,0.319,magnetics-only,good,1,rdcon,2,3.0\n39915,0.319,magnetics-only,good,1,stride,2,2.0\n")
    _write(root, "stability/schema.json", json.dumps({
        "rules": ["no cross-n combination"],
        "energies": "DCON least-stable normalized eigenvalues (not Joules).",
        "column_patterns": {"{t}": "full | trunc", "{r}": "256 | 512"},
        "column_dictionary": {
            "efit_label": {"type": "str", "unit": "", "meaning": "#1331 label"},
            "dcon_{t}_{r}_W_t": {"type": "float", "unit": "", "meaning": "DCON total energy"}}}))
    _write(root, "stability/README.md", "# Stability atlas\nNever combine values across n.\n")
    _write(root, "zeff/zeff.csv",
           "contract_version,shot,t_start_s,t_end_s,window_kind,status,zeff,conductivity_model\n"
           "zeff-1,39916,0.30,0.32,flattop,ok,1.74,redl\n")
    _write(root, "confinement/table.csv",
           "record_id,shot,time_efit_s,efit_lineage,efit_quality,tau_e_th_s,accepted\nVEST:39915:319,39915,0.319,magnetics,good,0.001,True\n")
    _write(root, "lane_v/efit_base.csv",
           "shot,time_efit_s,efit_lineage,efit_quality,normalized_beta\n39915,0.319,magnetics,good,0.05\n")
    _write(root, "lane_v/MANIFEST.json", json.dumps({
        "units": {"normalized_beta": "-"}, "vaft_git": "ff94",
        "command": ["build_efit_base.py", "--state", "/home/someone/runs/atlas/v1/state.csv"],
        "inputs": {"state": "/home/someone/runs/atlas/v1/state.csv"}}))
    monkeypatch.setenv("VAFT_ATLAS_DIR", str(root))
    return root


def test_the_atlas_listing_names_every_table_and_what_is_present(atlas):
    result = _json(tools.list_atlas_tables())
    rows = {row["name"]: row for row in result["items"]}
    assert set(rows) == set(_atlas.BY_NAME)
    assert rows["state"]["present"] and rows["state"]["rows"] == 4
    assert not rows["kinetic_profiles"]["present"] and rows["kinetic_profiles"]["rows"] is None
    assert rows["stability"]["must_filter"] == ["n_tor"]
    assert rows["stability"]["lane"] == "N"


def test_each_schema_format_describes_its_columns(atlas):
    state = _json(tools.describe_atlas_table("state"))
    columns = {c["name"]: c for c in state["columns"]}
    assert columns["q95"]["definition"] == "edge safety factor"
    assert state["provenance"]["vaft_git"] == "abc123" and len(state["provenance"]["sha256"]) == 64
    assert "command" not in state["provenance"]  # build commands carry absolute paths
    assert any("censored" in caveat for caveat in state["caveats"])

    transport = {c["name"]: c for c in _json(tools.describe_atlas_table("transport"))["columns"]}
    assert transport["qe_gb"]["unit"] == "gB" and transport["qe_gb"]["category"] == "tglf_predicted"

    pairs = {c["name"]: c for c in _json(tools.describe_atlas_table("transport_sensitivity_pairs"))["columns"]}
    assert pairs["q_tot_gb_sat_spread_es"]["definition"] == "SAT spread"

    stability = _json(tools.describe_atlas_table("stability"))
    columns = {c["name"]: c for c in stability["columns"]}
    assert "efit_quality" in columns and "efit_label" not in columns
    assert columns["dcon_full_256_W_t"]["pattern"] == "dcon_{t}_{r}_W_t"
    assert "no cross-n combination" in stability["rules"]
    assert "Never combine values across n" in stability["readme"]
    assert "not Joules" in stability["schema_notes"]["energies"]

    base = {c["name"]: c for c in _json(tools.describe_atlas_table("op_space_base"))["columns"]}
    assert base["normalized_beta"]["unit"] == "-"


def test_old_spellings_come_back_in_contract_v1_spelling(atlas):
    result = _json(tools.query_atlas_table("stability", where=[{"column": "n_tor", "op": "==", "value": 1}]))
    assert {row["efit_lineage"] for row in result["rows"]} == {"magnetics", "electron_kinetic"}
    assert all("efit_quality" in row and "efit_label" not in row for row in result["rows"])
    # The old spellings are accepted as filter input too.
    old = _json(tools.query_atlas_table("stability", where=[
        {"column": "n_tor", "op": "==", "value": 1},
        {"column": "efit_label", "op": "==", "value": "good"},
        {"column": "efit_lineage", "op": "==", "value": "magnetics-only"}]))
    assert old["total_matched"] == 1 and old["rows"][0]["time_efit_s"] == 0.319
    assert old["provenance"]["atlas_version"] == ["1"]


def test_atlas_answers_never_carry_the_build_machine_paths(atlas):
    texts = [json.dumps(tools.describe_atlas_table(name)) for name in ("op_space_base", "stability", "state")]
    texts.append(json.dumps(tools.query_atlas_table(
        "stability", where=[{"column": "n_tor", "op": "==", "value": 1}], columns=["slice_dir"])))
    for text in texts:
        assert "/home/someone" not in text
    rows = tools.query_atlas_table("stability", where=[{"column": "n_tor", "op": "==", "value": 1}],
                                   columns=["slice_dir"])["rows"]
    assert rows[0]["slice_dir"] == ".../39915_0.319"
    assert tools.describe_atlas_table("op_space_base")["provenance"].get("vaft_git") == "ff94"


def test_filters_follow_the_column_type_and_skip_missing_cells(atlas):
    pinned = {"column": "n_tor", "op": "==", "value": 1}
    as_text = tools.query_atlas_table("stability", where=[pinned, {"column": "ideal_stable_full_edge", "op": "==",
                                                                   "value": "false"}])
    as_bool = tools.query_atlas_table("stability", where=[pinned, {"column": "ideal_stable_full_edge", "op": "==",
                                                                   "value": False}])
    assert as_text["total_matched"] == as_bool["total_matched"] == 1
    assert tools.query_atlas_table("stability", where=[{"column": "n_tor", "op": "==", "value": "1"}])[
        "total_matched"] == 2
    # r_w is missing for 42929: != never matches a missing cell.
    assert tools.query_atlas_table("state", where=[{"column": "r_w", "op": "!=", "value": 1.1}])["total_matched"] == 2


def test_lane_rules_are_refusals(atlas):
    with pytest.raises(tools.ToolInputError, match="n_tor"):
        tools.query_atlas_table("stability")
    with pytest.raises(tools.ToolInputError, match="n_tor"):
        tools.query_atlas_table("stability", where=[{"column": "n_tor", "op": "in", "value": [1, 2]}])
    with pytest.raises(tools.ToolInputError, match="solver"):
        tools.query_atlas_table("stability_surfaces", where=[{"column": "n_tor", "op": "==", "value": 1}])
    with pytest.raises(tools.ToolInputError, match="tglf_config"):
        tools.query_atlas_table("transport_sensitivity")
    surfaces = _json(tools.query_atlas_table("stability_surfaces", where=[
        {"column": "n_tor", "op": "==", "value": 1}, {"column": "solver", "op": "==", "value": "stride"}]))
    assert [row["delta_prime"] for row in surfaces["rows"]] == [2.0]


def test_queries_filter_sort_select_and_count(atlas):
    result = _json(tools.query_atlas_table(
        "state",
        where=[{"column": "shot", "op": "==", "value": 39915}, {"column": "r_w", "op": ">", "value": 1.15}],
        columns=["r_w"], order_by=["-r_w"], count_by=["efit_lineage"]))
    assert result["total_matched"] == 2
    assert result["columns"] == ["shot", "time_efit_s", "efit_lineage", "r_w"]
    assert [row["r_w"] for row in result["rows"]] == [1.4, 1.2]
    assert {c["value"]: c["rows"] for c in result["counts"]["efit_lineage"]} == {"magnetics": 1, "electron_kinetic": 1}
    missing = _json(tools.query_atlas_table("state", where=[{"column": "r_w", "op": "isnull"}]))
    assert missing["rows"][0]["shot"] == 42929 and missing["rows"][0]["r_w"] is None
    top = _json(tools.query_atlas_table("transport_sensitivity_pairs", order_by=["-q_tot_gb_sat_spread_es"], limit=1))
    assert top["rows"][0]["r_over_a"] == 0.5 and top["total_matched"] == 3
    assert top["truncated"]["count"] >= 1  # 3 matched, 1 kept
    zeff = _json(tools.query_atlas_table("zeff_windows"))
    assert "conductivity_model" in zeff["columns"] and any("conductivity_model" in r for r in zeff["rules"])


def test_queries_refuse_unknown_columns_and_operators(atlas):
    for bad in ([{"column": "nope", "op": "==", "value": 1}], [{"column": "shot", "op": "~=", "value": 1}],
                [{"column": "shot", "op": "in", "value": 3}], ["shot == 1"]):
        with pytest.raises(tools.ToolInputError):
            tools.query_atlas_table("state", where=bad)
    with pytest.raises(tools.ToolInputError, match="unknown columns"):
        tools.query_atlas_table("state", columns=["shot", "__class__"])
    with pytest.raises(tools.ToolInputError, match="unknown atlas table"):
        tools.query_atlas_table("../../etc/passwd")


def test_the_atlas_reads_only_inside_its_directory(atlas, tmp_path):
    outside = tmp_path / "outside.csv"
    outside.write_text("shot,time_efit_s,efit_lineage\n1,0.1,magnetics\n", encoding="utf-8")
    (atlas / "v1" / "state.csv").unlink()
    try:
        (atlas / "v1" / "state.csv").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(tools.ToolInputError, match="not present"):
        tools.query_atlas_table("state")


def test_the_atlas_needs_its_directory(monkeypatch):
    monkeypatch.delenv("VAFT_ATLAS_DIR", raising=False)
    with pytest.raises(tools.ToolInputError, match="VAFT_ATLAS_DIR is not set"):
        tools.list_atlas_tables()


def test_atlas_results_stay_under_the_byte_cap(atlas):
    wide = ",".join(f"c{i}" for i in range(300))
    _write(atlas, "lane_v/efit_base.csv", "shot,time_efit_s,efit_lineage," + wide + "\n" +
           "\n".join(f"{i},0.3,magnetics," + ",".join(["x" * 150] * 300) for i in range(400)))
    result = tools.query_atlas_table("op_space_base", columns=[f"c{i}" for i in range(250)], limit=500)
    assert len(json.dumps(result, allow_nan=False)) < 60_000
    assert result["truncated"]["count"] >= 1


# -- datasets -------------------------------------------------------------------------


def test_a_packaged_shot_is_inspected_with_provenance():
    result = _json(tools.inspect_dataset(shot=39915))
    assert result["dataset"]["kind"] == "sample" and result["dataset"]["shot"] == 39915
    equilibrium = next(row for row in result["items"] if row["ids"] == "equilibrium")
    assert equilibrium["times"] >= 1 and equilibrium["time_first_s"] <= equilibrium["time_last_s"]


def test_equilibrium_summary_matches_by_time_and_equals_the_direct_extraction():
    from vaft.database._summary import extract_equilibrium_global
    from vaft.omas.sample import sample_ods

    direct = extract_equilibrium_global(sample_ods(39915), 39915)
    times = _json(tools.list_equilibrium_times(shot=39915))["times_s"]
    assert times == [row["time_s"] for row in direct]
    target = direct[3]
    result = _json(tools.get_equilibrium_summary(shot=39915, time=target["time_s"] + 1e-5))
    assert result["matched"]["time_s"] == target["time_s"]
    row = result["slices"][0]
    for key in ("q_95", "beta_normal", "li_3", "ip_kA"):
        assert row[key] == pytest.approx(target[key], rel=1e-12, nan_ok=True)
    with pytest.raises(tools.ToolInputError, match="no slice within"):
        tools.get_equilibrium_summary(shot=39915, time=target["time_s"] + 0.5)


def test_a_data_path_is_read_without_creating_it():
    from vaft.omas.sample import sample_ods

    result = _json(tools.inspect_data_path("equilibrium.time_slice.*.global_quantities.q_95", shot=39915,
                                           time=0.32, tolerance=1e-3))
    ods = sample_ods(39915)
    index = result["matched"]["slice"]
    assert float(ods["equilibrium.time"][index]) == pytest.approx(result["matched"]["time_s"])
    assert result["value"] == pytest.approx(float(ods[f"equilibrium.time_slice.{index}.global_quantities.q_95"]))
    assert _json(tools.inspect_data_path("summary.global_quantities.no_such_leaf", shot=39915))["present"] is False
    with pytest.raises(tools.ToolInputError, match="pass time"):
        tools.inspect_data_path("equilibrium.time_slice.*.global_quantities.q_95", shot=39915)


def test_time_matching_refuses_what_it_cannot_match(monkeypatch):
    # An unmatchable time or tolerance is refused before the whole-shot
    # extraction, which costs seconds per call (cold review 0.8.0 tests F4).
    import vaft.database._summary

    monkeypatch.setattr(vaft.database._summary, "extract_equilibrium_global",
                        lambda *a, **k: pytest.fail("extracted the shot before validating the arguments"))
    for time, tolerance in ((float("nan"), None), (0.32, float("nan")), (0.32, float("inf")), (0.32, 0.0)):
        with pytest.raises(tools.ToolInputError):
            tools.get_equilibrium_summary(shot=39915, time=time, tolerance=tolerance)
    with pytest.raises(tools.ToolInputError, match="time slice only under"):
        tools.inspect_data_path("magnetics.flux_loop.*.name", shot=39915, time=0.3)


def test_a_shot_without_a_sample_needs_the_database_switch(monkeypatch):
    import vaft.database

    monkeypatch.delenv("VAFT_MCP_DATABASE", raising=False)
    monkeypatch.setattr(vaft.database, "open", lambda *a, **k: pytest.fail("database contacted"))
    with pytest.raises(ValueError, match="VAFT_MCP_DATABASE=1"):
        tools.inspect_dataset(shot=1)
    with pytest.raises(ValueError, match="VAFT_MCP_DATABASE=1"):
        tools.inspect_dataset(shot=39915, database_source="main")


def test_a_database_failure_reports_its_class_and_never_its_text(monkeypatch):
    import vaft.database

    def refuse(*args, **kwargs):
        raise PermissionError("403 for user hs_user at http://hsds.internal:5101 password=hunter22")

    monkeypatch.setenv("VAFT_MCP_DATABASE", "1")
    monkeypatch.setattr(vaft.database, "open", refuse)
    with pytest.raises(ValueError) as caught:
        tools.inspect_dataset(shot=1, database_source="main")
    text = str(caught.value)
    assert "PermissionError" in text and "hunter22" not in text and "hsds.internal" not in text


SECRET = "GET http://hsds.internal:5101/?domain=/main/1/x.h5 user=hs_user 403"


@pytest.fixture
def database_handle(monkeypatch):
    import vaft.database

    handle = Mock(spec=["close"])
    monkeypatch.setenv("VAFT_MCP_DATABASE", "1")
    monkeypatch.setattr(vaft.database, "open", lambda shot, source: handle)
    monkeypatch.setattr(_source, "_data_dictionary_version", lambda ods: "3.41.0")
    return handle


def test_database_first_read_error_takes_precedence_over_close(database_handle, monkeypatch):
    monkeypatch.setattr(_source, "_data_dictionary_version", Mock(side_effect=KeyError(SECRET)))
    database_handle.close.side_effect = OSError(SECRET)
    with pytest.raises(ValueError) as caught:
        _source._database(1, "main")
    assert str(caught.value) == "database shot 1 (source main) is unavailable: KeyError"
    assert caught.value.__suppress_context__
    database_handle.close.assert_called_once_with()


@pytest.mark.parametrize("stage, failure", [
    ("_data_dictionary_version", KeyboardInterrupt()),
    ("_vaft_version", OSError("local version failure")),
    ("Dataset", RuntimeError("construction failed")),
])
def test_database_closes_before_handoff_without_relabelling(database_handle, monkeypatch, stage, failure):
    monkeypatch.setattr(_source, stage, Mock(side_effect=failure))
    database_handle.close.side_effect = OSError(SECRET)
    with pytest.raises(type(failure)) as caught:
        _source._database(1, "main")
    assert caught.value is failure
    database_handle.close.assert_called_once_with()


@pytest.mark.parametrize("failure", [RuntimeError("tool bug"), KeyboardInterrupt(), SystemExit(2)])
def test_database_close_preserves_body_exception_and_traceback(database_handle, failure):
    database_handle.close.side_effect = OSError(SECRET)
    dataset = _source._database(1, "main")
    with pytest.raises(type(failure)) as caught, dataset.reading():
        raise failure
    assert caught.value is failure
    assert failure.__traceback__.tb_next is None
    database_handle.close.assert_called_once_with()


def test_database_read_error_takes_precedence_over_close(database_handle):
    database_handle.close.side_effect = RuntimeError(SECRET)
    with pytest.raises(ValueError) as caught, _source._database(1, "main").reading():
        raise PermissionError(SECRET)
    assert str(caught.value) == "database shot 1 (source main) could not be read: PermissionError"
    assert caught.value.__suppress_context__
    database_handle.close.assert_called_once_with()


def test_database_close_failure_after_success_reports_only_its_class(database_handle):
    database_handle.close.side_effect = RuntimeError(SECRET)
    dataset = _source._database(1, None)
    with pytest.raises(ValueError) as caught, dataset.reading() as data:
        assert data is database_handle
        database_handle.close.assert_not_called()
    assert str(caught.value) == "database shot 1 (source default) could not be closed: RuntimeError"
    assert caught.value.__suppress_context__
    database_handle.close.assert_called_once_with()


@pytest.mark.parametrize("stage", ["first_read", "body", "success"])
def test_database_close_interrupt_propagates(database_handle, monkeypatch, stage):
    database_handle.close.side_effect = KeyboardInterrupt()
    if stage == "first_read":
        monkeypatch.setattr(_source, "_data_dictionary_version", Mock(side_effect=OSError(SECRET)))
    with pytest.raises(KeyboardInterrupt), _source._database(1, "main").reading():
        if stage == "body":
            raise RuntimeError("tool bug")
    database_handle.close.assert_called_once_with()


@pytest.mark.parametrize("kind", ["sample", "artifact"])
def test_reading_leaves_local_data_and_errors_alone_without_close(kind):
    data = Mock(spec=["close"])
    dataset = _source.Dataset(data, {"kind": kind})
    with dataset.reading() as opened:
        assert opened is data
    failure = OSError("local error")
    with pytest.raises(OSError) as caught, dataset.reading():
        raise failure
    assert caught.value is failure
    data.close.assert_not_called()


class _Dataset:
    """An h5pyd dataset that serves ``value``, or raises a remote-looking ``OSError`` on read."""

    def __init__(self, value, fail=False):
        self.value = np.asarray(value)
        self.shape, self.dtype, self.fail = self.value.shape, self.value.dtype, fail

    def __getitem__(self, selection):
        if self.fail:
            raise OSError(SECRET)
        return self.value[selection]


class _File(dict):
    def __init__(self, name, datasets):
        super().__init__({name: dict(datasets)})
        self.closed = False

    def close(self):
        self.closed = True


class _H5pyd:
    def __init__(self, files):
        self.files, self.opened = files, []

    def File(self, uri, mode):
        self.opened.append(self.files[uri])
        return self.files[uri]

    def Folder(self, path, mode=None):
        return [uri.rsplit("/", 1)[-1] for uri in self.files] + ["master.h5"]


def _hsds(failing=()):
    """Shot 1 in ``main`` as HSDS IMAS images; a dataset named in ``failing`` raises on read."""
    def ids(name, datasets):
        return f"hdf5://main/1/{name}.h5", _File(name, {
            key: _Dataset(value, fail=f"{name}/{key}" in failing) for key, value in datasets.items()})

    return _H5pyd(dict([
        ids("dataset_description", {"ids_properties&version_put&data_dictionary": np.asarray(b"3.41.0")}),
        ids("magnetics", {"time": np.linspace(0.0, 0.4, 5), "ip[]&AOS_SHAPE": [1],
                          "ip[]&data": [np.arange(5.0)]}),
        ids("equilibrium", {"time": [0.30, 0.31], "time_slice[]&AOS_SHAPE": [2],
                            "time_slice[]&global_quantities&ip": [1.0e5, 1.1e5]}),
    ]))


@pytest.fixture
def lazy_database(monkeypatch):
    """``vaft.database.open`` over a fake HSDS, eager ``load`` forbidden; returns the fake's builder."""
    import vaft.database
    from vaft.database.lazy_ods import HSDSODS, HSDSStore

    state = {}

    def serve(failing=()):
        state["module"] = _hsds(failing)
        return state["module"]

    def open_lazy(shot, source=None, **kwargs):
        store = HSDSStore(shot, source, h5pyd_module=state["module"])
        return HSDSODS(store=store, consistency_check=True)

    monkeypatch.setenv("VAFT_MCP_DATABASE", "1")
    monkeypatch.setattr(vaft.database, "load", lambda *a, **k: pytest.fail("eager load of the whole shot"))
    monkeypatch.setattr(vaft.database, "open", open_lazy)
    serve()
    return serve


def _closed(module):
    """Whether every IDS file the call opened was closed again (and at least one was opened)."""
    return bool(module.opened) and all(handle.closed for handle in module.opened)


def test_a_database_shot_is_read_lazily_and_its_handles_closed(lazy_database):
    module = lazy_database()
    result = _json(tools.inspect_dataset(shot=1, database_source="main"))
    assert result["dataset"]["loader"] == "vaft.database.open"
    assert result["dataset"]["data_dictionary"] == "3.41.0"
    assert {row["ids"]: row["times"] for row in result["items"]} == {
        "dataset_description": None, "equilibrium": 2, "magnetics": 5}
    assert _closed(module)
    assert _json(tools.list_equilibrium_times(shot=1, database_source="main"))["times_s"] == [0.30, 0.31]
    value = _json(tools.inspect_data_path("equilibrium.time_slice.*.global_quantities.ip", shot=1,
                                          database_source="main", time=0.31))
    assert value["value"] == 1.1e5 and value["matched"]["slice"] == 1
    # a structure node comes back as plain data, readable after the handles closed
    node = _json(tools.inspect_data_path("equilibrium.time_slice.0", shot=1, database_source="main"))
    assert node["value"] == {"children": ["global_quantities"]}
    absent = _json(tools.inspect_data_path("magnetics.flux_loop.0.flux.data", shot=1, database_source="main"))
    assert absent["present"] is False


@pytest.mark.parametrize("failing, call", [
    ("magnetics/time", lambda: tools.inspect_dataset(shot=1, database_source="main")),
    ("magnetics/ip[]&data", lambda: tools.inspect_data_path("magnetics.ip.0.data", shot=1, database_source="main")),
    ("equilibrium/time", lambda: tools.list_equilibrium_times(shot=1, database_source="main")),
    # the summary's updaters absorb exceptions: the bulk read before them must not
    ("equilibrium/time_slice[]&global_quantities&ip",
     lambda: tools.get_equilibrium_summary(shot=1, database_source="main")),
])
def test_a_remote_read_failure_inside_a_tool_reports_its_class_and_never_its_text(lazy_database, failing, call):
    module = lazy_database(failing=(failing,))
    with pytest.raises(ValueError) as caught:
        call()
    text = str(caught.value)
    assert "could not be read: OSError" in text
    assert "hsds.internal" not in text and "hs_user" not in text
    assert _closed(module)


def test_an_ids_whose_index_fails_is_reported_not_answered_absent(lazy_database, monkeypatch):
    # h5pyd reports a failed link lookup as KeyError (and ``in`` as False);
    # read as "absent", a 403 would answer present: false instead of an error.
    module = lazy_database()
    magnetics = module.files["hdf5://main/1/magnetics.h5"]

    def unreachable(*args):
        raise KeyError(SECRET)

    monkeypatch.setattr(magnetics, "keys", unreachable, raising=False)  # this file only
    monkeypatch.setattr(magnetics, "items", unreachable, raising=False)
    with pytest.raises(ValueError) as caught:
        tools.inspect_data_path("magnetics.ip.0.data", shot=1, database_source="main")
    text = str(caught.value)
    assert "could not be read: HSDSIndexError" in text and "hsds.internal" not in text
    assert _closed(module)


def test_a_failure_at_the_first_read_closes_what_it_opened(lazy_database):
    module = lazy_database(failing=("dataset_description/ids_properties&version_put&data_dictionary",))
    with pytest.raises(ValueError, match="is unavailable: OSError") as caught:
        tools.inspect_dataset(shot=1, database_source="main")
    assert "hsds.internal" not in str(caught.value)
    assert _closed(module)


def test_a_vaft_error_on_a_database_shot_is_not_relabelled_a_read_failure(lazy_database, monkeypatch):
    module = lazy_database()

    def broken(ods, ids):
        raise RuntimeError("a bug in VAFT")

    monkeypatch.setattr(tools, "_times", broken)
    with pytest.raises(RuntimeError, match="a bug in VAFT"):
        tools.inspect_dataset(shot=1, database_source="main")
    with pytest.raises(tools.ToolInputError, match="time-slice index"):
        tools.inspect_data_path("equilibrium.time_slice.*.global_quantities.ip", shot=1, database_source="main")
    assert _closed(module)


def test_artifacts_resolve_only_inside_their_directory(tmp_path, monkeypatch):
    from vaft.data.resources import data_path, require_repository_sample

    root = tmp_path / "artifacts"
    root.mkdir()
    gfile = require_repository_sample(data_path("efit/g039915.00319"))
    (root / "g039915").write_bytes(Path(gfile).read_bytes())
    monkeypatch.setenv("VAFT_ARTIFACT_DIR", str(root))
    result = _json(tools.list_equilibrium_times(artifact="g039915"))
    assert result["dataset"]["kind"] == "artifact" and result["dataset"]["artifact"] == "g039915"
    assert result["count"] == 1
    assert str(tmp_path) not in json.dumps(result)
    for path in ("../outside", "/etc/passwd", "~/x", "C:\\x", "missing"):
        with pytest.raises(tools.ToolInputError, match="no readable artifact"):
            tools.inspect_dataset(artifact=path)
    linked = root / "linked"
    linked.mkdir()
    outside = tmp_path / "outside.h5"
    outside.write_bytes(b"x")
    try:
        (linked / "entry.h5").symlink_to(outside)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="links outside"):
            tools.inspect_dataset(artifact="linked")
    monkeypatch.delenv("VAFT_ARTIFACT_DIR")
    with pytest.raises(tools.ToolInputError, match="VAFT_ARTIFACT_DIR is not set"):
        tools.inspect_dataset(artifact="g039915")


def test_exactly_one_dataset_is_named():
    with pytest.raises(ValueError, match="exactly one"):
        tools.inspect_dataset()
    with pytest.raises(ValueError, match="exactly one"):
        tools.inspect_dataset(shot=39915, artifact="x")


def test_stability_atlas_version_2_reads_the_same_way(atlas):
    """Lane N's v2 (n = 1..6, raw / QA / physical layers) keeps the v1 spellings on disk."""
    _write(atlas, "stability/atlas_n.csv",
           "shot,time_efit_s,efit_lineage,efit_label,n_tor,ideal_unstable_full_edge,dcon_full_sign_class,"
           "rdcon_qa_status,atlas_version\n"
           "40331,0.324,magnetics-only,admissible,1,True,negative,RESOLVED,2\n"
           "40331,0.324,magnetics-only,admissible,4,True,negative,NOT_APPLICABLE,2\n"
           "39915,0.317,electron-kinetic,good,1,False,positive,RESOLVED,2\n")
    result = tools.query_atlas_table("stability", where=[
        {"column": "n_tor", "op": "==", "value": 1}, {"column": "ideal_unstable_full_edge", "op": "==", "value": True}])
    assert [(r["shot"], r["efit_lineage"], r["efit_quality"]) for r in result["rows"]] == [
        (40331, "magnetics", "admissible")]
    assert result["provenance"]["atlas_version"] == ["2"]
