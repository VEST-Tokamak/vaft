"""Focused checks for the opt-in suite inventory in .github/scripts/test_inventory.py."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[3] / ".github" / "scripts" / "test_inventory.py"
_spec = importlib.util.spec_from_file_location("vaft_suite_inventory_script", SCRIPT)
inventory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inventory)


def _item(nodeid, parent_id, originalname, markers=(), params=False):
    return SimpleNamespace(
        nodeid=nodeid,
        name=nodeid.rsplit("::", 1)[-1],
        originalname=originalname,
        parent=SimpleNamespace(nodeid=parent_id),
        callspec=SimpleNamespace(id=nodeid) if params else None,
        iter_markers=lambda markers=markers: [SimpleNamespace(name=m) for m in markers],
    )


def _report(when="call", skipped=False, passed=False, failed=False, longrepr=None, **extra):
    return SimpleNamespace(
        when=when, skipped=skipped, passed=passed, failed=failed, longrepr=longrepr, **extra
    )


def test_parameter_expansion_and_marker_selection_from_synthetic_items():
    observer = inventory.InventoryObserver()
    items = [
        _item("test_a.py::test_p[a[0]]", "test_a.py", "test_p", ["parametrize"], params=True),
        _item("test_a.py::test_p[b]x[]", "test_a.py", "test_p", ["parametrize"], params=True),
        _item("test_a.py::TestK::test_q[1]", "test_a.py::TestK", "test_q", ["parametrize", "core"], True),
        _item("test_b.py::test_plain", "test_b.py", "test_plain", ["core"]),
    ]
    deselected = [
        _item("test_b.py::test_slow", "test_b.py", "test_slow", ["slow", "integration"]),
        # Wholly deselected parametrisation, as with `-m core` on an unmarked module.
        *(_item(f"test_c.py::TestR::test_r[{i}]", "test_c.py::TestR", "test_r", ["slow"], True) for i in range(3)),
    ]
    observer.pytest_deselected(deselected)
    observer.pytest_collection_finish(SimpleNamespace(items=items))

    report = inventory.build_report(observer, ["-m", "not slow"], 0)

    totals = report["totals"]
    assert (totals["collected"], totals["selected"], totals["deselected"], totals["modules"]) == (8, 4, 4, 3)
    assert (totals["parametrized_items"], totals["parametrized_selected"]) == (6, 3)
    assert report["modules"]["test_b.py"] == {"selected": 1, "deselected": 1}
    assert report["largest_modules"] == [
        {"module": "test_a.py", "collected": 3, "selected": 3, "deselected": 0},
        {"module": "test_c.py", "collected": 3, "selected": 0, "deselected": 3},
        {"module": "test_b.py", "collected": 2, "selected": 1, "deselected": 1},
    ]
    assert report["markers"]["selected"]["core"] == 2
    assert report["markers"]["selected"]["slow"] == 0
    assert report["markers"]["selected"]["perf"] == 0
    assert report["markers"]["deselected"]["slow"] == 4
    assert report["markers"]["deselected"]["integration"] == 1
    assert report["parametrize"]["functions"] == 3
    assert report["parametrize"]["major"] == [
        {"function": "test_c.py::TestR::test_r", "items": 3, "selected": 0},
        {"function": "test_a.py::test_p", "items": 2, "selected": 2},
        {"function": "test_a.py::TestK::test_q", "items": 1, "selected": 1},
    ]
    top1 = inventory.build_report(observer, [], 0, top=1)
    assert [m["module"] for m in top1["largest_modules"]] == ["test_a.py"]
    assert [f["function"] for f in top1["parametrize"]["major"]] == ["test_c.py::TestR::test_r"]
    # The observer only read the list it was given.
    assert [i.nodeid for i in items][0] == "test_a.py::test_p[a[0]]" and len(items) == 4


def test_skips_expected_failures_and_warnings_stay_separate():
    observer = inventory.InventoryObserver()
    observer.pytest_collectreport(_report(skipped=True, longrepr=("m.py", 1, "Skipped: no backend")))
    observer.pytest_collectreport(_report(passed=True))
    observer.pytest_runtest_logreport(
        _report(when="setup", skipped=True, longrepr=("t.py", 3, "Skipped: no hsds"))
    )
    observer.pytest_runtest_logreport(_report(skipped=True, wasxfail="known bug"))
    observer.pytest_runtest_logreport(_report(passed=True, wasxfail="fixed?"))
    observer.pytest_runtest_logreport(_report(passed=True))
    msg = warnings.WarningMessage(DeprecationWarning("old"), DeprecationWarning, "/elsewhere/x.py", 4)
    observer.pytest_warning_recorded(msg, "runtest", "t.py::test", None)
    # An item carrying a skipif marker is only a marker, never a skip.
    observer.pytest_collection_finish(
        SimpleNamespace(items=[_item("t.py::test_cond", "t.py", "test_cond", ["skipif"])])
    )

    report = inventory.build_report(observer, [], 0)

    assert report["skips"] == {"collection": {"no backend": 1}, "runtime": {"no hsds": 1}}
    assert report["expected_failures"] == {"xfailed": {"known bug": 1}, "xpassed": {"fixed?": 1}}
    assert report["totals"]["runtime_skips"] == 1
    assert report["markers"]["selected"]["skipif"] == 1
    assert report["warnings"] == {
        "by_category": {"DeprecationWarning": 1},
        "by_source": {"/elsewhere/x.py": {"DeprecationWarning": 1}},
    }


def test_delta_is_informational_and_rendering_is_deterministic(tmp_path):
    observer = inventory.InventoryObserver()
    observer.pytest_collection_finish(
        SimpleNamespace(items=[_item("t.py::test_a", "t.py", "test_a", ["core"])])
    )
    current = inventory.build_report(observer, [], 0)
    base = {"totals": {"selected": 3, "gone": 2}, "markers": {"selected": {"core": 3}}}

    delta = inventory.compute_delta(current, base)

    assert delta["informational"] is True
    assert delta["totals"]["selected"] == {"base": 3, "current": 1, "change": -2}
    assert delta["totals"]["gone"] == {"base": 2, "current": 0, "change": -2}
    assert delta["selected_markers"]["core"]["change"] == -2
    assert current["exit_status"] == 0  # a shrinking suite changes nothing here
    assert inventory.render(current) == inventory.render(json.loads(inventory.render(current)))

    good = tmp_path / "good.json"
    good.write_text(json.dumps(base), encoding="utf-8")
    assert inventory.load_delta(current, good) == delta
    for name, text in {
        "list": "[]",
        "text_total": '{"totals": {"selected": "3"}}',
        "bool_total": '{"totals": {"selected": true}}',
        "totals_list": '{"totals": [1]}',
        "markers_list": '{"markers": []}',
        "truncated": '{"totals": ',
        "binary": None,
    }.items():
        path = tmp_path / f"{name}.json"
        if text is None:
            path.write_bytes(b"\xff\xfe\x00")
        else:
            path.write_text(text, encoding="utf-8")
        bad = inventory.load_delta(current, path)
        assert bad["informational"] is True and "unusable" in bad["error"], name
    assert "unusable" in inventory.load_delta(current, tmp_path / "missing.json")["error"]


def test_argv_split_defaults_to_safe_collection():
    assert inventory.split_argv(["--output", "r.json"]) == (["--output", "r.json"], ["--collect-only", "-q", "test"])
    assert inventory.split_argv(["--output", "r.json", "--"])[1] == ["--collect-only", "-q", "test"]
    assert inventory.split_argv(["--output", "r", "--", "-q", "-m", "core"])[1] == ["-q", "-m", "core"]


def test_end_to_end_on_a_synthetic_suite(tmp_path):
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    slow: s\n    integration: i\n    perf: p\n", encoding="utf-8"
    )
    (tmp_path / "test_alpha.py").write_text(
        textwrap.dedent(
            """
            import warnings
            import pytest

            @pytest.mark.parametrize("v", [1, 2, 3], ids=["a[0]", "b]x[", "c"])
            def test_p(v):
                assert v

            class TestK:
                @pytest.mark.parametrize("w", [1, 2])
                def test_q(self, w):
                    assert w

            @pytest.mark.slow
            @pytest.mark.parametrize("s", [1, 2, 3, 4])
            def test_slow(s):
                pass

            @pytest.mark.integration
            @pytest.mark.skipif(True, reason="no hsds")
            def test_int():
                pass

            @pytest.mark.xfail(reason="known")
            def test_xf():
                assert False

            def test_warn():
                warnings.warn("old api", UserWarning)
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / "test_beta.py").write_text(
        "import pytest\npytest.skip('no backend', allow_module_level=True)\n\ndef test_never():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "test_gamma.py").write_text("def test_g():\n    pass\n", encoding="utf-8")
    (tmp_path / "base.json").write_text("[]", encoding="utf-8")
    out = tmp_path / "out" / "report.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    args = [
        sys.executable, str(SCRIPT), "--output", str(out), "--top", "1",
        "--base", str(tmp_path / "base.json"), "--",
        "-q", "-p", "no:cacheprovider", "-c", str(tmp_path / "pytest.ini"),
        "--rootdir", str(tmp_path), "-m", "not slow", str(tmp_path),
    ]
    result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["exit_status"] == 0
    totals = report["totals"]
    assert (totals["selected"], totals["deselected"], totals["modules"]) == (9, 4, 2)
    assert (totals["parametrized_items"], totals["parametrized_selected"]) == (9, 5)
    assert report["modules"]["test_alpha.py"] == {"selected": 8, "deselected": 4}
    assert report["largest_modules"] == [
        {"module": "test_alpha.py", "collected": 12, "selected": 8, "deselected": 4}
    ]
    assert report["markers"]["deselected"]["slow"] == 4
    assert report["markers"]["selected"]["integration"] == 1
    assert report["markers"]["selected"]["skipif"] == 1
    assert report["parametrize"]["functions"] == 3
    assert report["parametrize"]["major"] == [
        {"function": "test_alpha.py::test_slow", "items": 4, "selected": 0}
    ]
    assert "unusable" in report["delta"]["error"]  # malformed base, pytest status kept
    assert report["skips"] == {"collection": {"no backend": 1}, "runtime": {"no hsds": 1}}
    assert report["expected_failures"]["xfailed"] == {"known": 1}
    assert report["warnings"]["by_source"]["test_alpha.py"] == {"UserWarning": 1}
    assert "timings" not in report  # opt-in only


def test_timings_accumulate_raw_durations_by_module_and_observed_phase():
    reports = []
    for _ in range(5):  # each rounds to 0.0 alone; the sum must survive
        reports.append(_report(passed=True, nodeid="a.py::test_x", duration=4e-7))
    for _ in range(3):
        reports.append(_report(when="setup", passed=True, nodeid="a.py::K::test_y[1]", duration=0.0004))
    reports.append(_report(skipped=True, wasxfail="known", nodeid="a.py::test_xf", duration=0.00025))
    # Setup skip: no call report exists, so no call phase may appear.
    reports.append(
        _report(when="setup", skipped=True, longrepr=("b.py", 1, "Skipped: x"), nodeid="b.py::test_s", duration=0.0003)
    )
    reports.append(_report(when="teardown", passed=True, nodeid="b.py::test_s", duration=0.0001))
    reports.append(_report(passed=True, nodeid="c.py::test_none"))  # no duration: not measured, not zero

    class NoDurationRead(SimpleNamespace):
        @property
        def duration(self):
            raise AssertionError("default observer must not read report.duration")

    # Default observer: collection of timings is off, duration is never touched.
    plain = inventory.InventoryObserver()
    assert plain.timings is False
    for report in reports:
        plain.pytest_runtest_logreport(report)
    plain.pytest_runtest_logreport(
        NoDurationRead(when="call", skipped=False, passed=True, failed=False, longrepr=None, nodeid="d.py::test_d")
    )
    assert plain.durations == {}
    default = inventory.build_report(plain, [], 0)
    assert "timings" not in default
    assert default["totals"]["executed"] == 9 and default["totals"]["xfailed"] == 1

    observer = inventory.InventoryObserver(timings=True)
    for report in reports:
        observer.pytest_runtest_logreport(report)
    timed = inventory.build_report(observer, [], 0)
    assert "timings" not in timed
    assert timed["totals"]["executed"] == 8 and timed["totals"]["xfailed"] == 1

    timings = inventory.timings_section(observer)
    assert timings["informational"] is True
    assert timings["modules"] == {
        "a.py": {"call": {"seconds": 0.000252, "count": 6}, "setup": {"seconds": 0.0012, "count": 3}},
        "b.py": {"setup": {"seconds": 0.0003, "count": 1}, "teardown": {"seconds": 0.0001, "count": 1}},
    }
    assert inventory.timings_section(inventory.InventoryObserver())["modules"] == {}


def test_timings_option_end_to_end_is_opt_in_and_keeps_status(tmp_path):
    (tmp_path / "test_one.py").write_text(
        textwrap.dedent(
            """
            import pytest

            def test_ok():
                pass

            @pytest.mark.xfail(reason="known")
            def test_xf():
                assert False

            def test_bad():
                assert False
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / "test_two.py").write_text(
        "import pytest\n\n@pytest.mark.skipif(True, reason='off')\ndef test_s():\n    pass\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    pytest_args = ["-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)]

    def run(name, *own, extra=()):
        out = tmp_path / f"{name}.json"
        args = [sys.executable, str(SCRIPT), "--output", str(out), *own, "--", *extra, *pytest_args]
        result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        return result.returncode, json.loads(out.read_text(encoding="utf-8"))

    plain_rc, plain = run("plain")
    timed_rc, timed = run("timed", "--timings")
    assert plain_rc == timed_rc == 1 and timed["exit_status"] == 1
    timings = timed.pop("timings")
    assert timed == plain and "timings" not in plain
    modules = timings["modules"]
    assert {p: v["count"] for p, v in modules["test_one.py"].items()} == {"setup": 3, "call": 3, "teardown": 3}
    assert {p: v["count"] for p, v in modules["test_two.py"].items()} == {"setup": 1, "teardown": 1}
    assert all(v["seconds"] >= 0 for phases in modules.values() for v in phases.values())

    collect_rc, collected = run("collect", "--timings", extra=["--collect-only"])
    assert collect_rc == 0 and collected["timings"]["modules"] == {}


def test_parameter_path_counts_only_exact_literal_labels():
    observer = inventory.InventoryObserver()
    selected = [
        _item("t.py::test_p[data/a.txt]", "t.py", "test_p", params=True),
        _item("t.py::test_p[data/m.txt]", "t.py", "test_p", params=True),
        *(_item("t.py::test_p[data/r.txt]", "t.py", "test_p", params=True) for _ in range(2)),
        _item("t.py::test_p[x[data/c.txt]]", "t.py", "test_p", params=True),  # custom bracket ID
        _item("t.py::test_p[pre-data/s.txt]", "t.py", "test_p", params=True),  # suffix decoy
        _item("t.py::test_n[data/n.txt]", "t.py", "test_n"),  # not parametrized
    ]
    deselected = [
        _item("t.py::TestK::test_q[data/k.json]", "t.py::TestK", "test_q", params=True),
        _item("u.py::test_u[data/m.txt]", "u.py", "test_u", params=True),
    ]
    observer.pytest_deselected(deselected)
    observer.pytest_collection_finish(SimpleNamespace(items=selected))
    before = inventory.render(inventory.build_report(observer, [], 0))
    basis = {"informational": True, "basis": "literal pytest parameter ID"}

    def section(path):
        return inventory.parameter_path_section(observer, path)

    assert section("data/k.json") == dict(
        basis, path="data/k.json", selected=0, deselected=1, status="unique_label",
        nodeid="t.py::TestK::test_q[data/k.json]",
    )
    assert section("data/a.txt")["nodeid"] == "t.py::test_p[data/a.txt]"
    assert section("data/m.txt") == dict(basis, path="data/m.txt", selected=1, deselected=1, status="ambiguous")
    assert section("data/r.txt") == dict(basis, path="data/r.txt", selected=2, deselected=0, status="ambiguous")
    for path in ("data/c.txt", "data/s.txt", "data/n.txt", "data/missing.txt", "other/a.txt", "DATA/a.txt",
                 "a/data/a.txt"):
        assert section(path) == dict(basis, path=path, selected=0, deselected=0, status="unmatched"), path
    for path in ("a.txt", "", "data/", "/data/a.txt", "data//a.txt", "./data/a.txt", "data/../data/a.txt",
                 "data/..", "/home/someone/secret/data/a.txt", "data\\a.txt", "C:/data/a.txt",
                 "C:\\data\\a.txt", "data/a b.txt", "data/a.txt\n", "data/\u00e4.txt", "x[data/c.txt]"):
        assert section(path) == dict(basis, status="unsupported"), path
    # Pure: the default report is unchanged by any lookup.
    assert inventory.render(inventory.build_report(observer, [], 0)) == before
    assert "parameter_path" not in json.loads(before)


def test_parameter_path_option_end_to_end_is_opt_in_and_keeps_status(tmp_path):
    (tmp_path / "test_one.py").write_text(
        textwrap.dedent(
            """
            import pytest

            @pytest.mark.parametrize("p", [1, 2], ids=["data/a.txt", "data/b.txt"])
            def test_p(p):
                pass

            class TestK:
                @pytest.mark.parametrize("p", [1], ids=["data/k.json"])
                def test_q(self, p):
                    pass

            def test_bad():
                assert False
            """
        ),
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    pytest_args = ["-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), "-k", "not test_q", str(tmp_path)]

    def run(name, *own, extra=()):
        out = tmp_path / f"{name}.json"
        args = [sys.executable, str(SCRIPT), "--output", str(out), *own, "--", *extra, *pytest_args]
        result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        return result.returncode, out.read_text(encoding="utf-8")

    plain_rc, plain = run("plain")
    path_rc, enabled = run("path", "--parameter-path", "data/k.json")
    assert plain_rc == path_rc == 1
    report = json.loads(enabled)
    assert report["exit_status"] == 1
    assert report.pop("parameter_path") == {
        "informational": True, "basis": "literal pytest parameter ID", "path": "data/k.json",
        "selected": 0, "deselected": 1, "status": "unique_label", "nodeid": "test_one.py::TestK::test_q[data/k.json]",
    }
    assert inventory.render(report) == plain and "parameter_path" not in json.loads(plain)

    collect_rc, collected = run("collect", "--parameter-path", "data/a.txt", extra=["--collect-only"])
    collected = json.loads(collected)
    assert collect_rc == 0 and collected["totals"]["executed"] == 0
    assert collected["parameter_path"]["status"] == "unique_label"
    assert (collected["parameter_path"]["selected"], collected["parameter_path"]["deselected"]) == (1, 0)
