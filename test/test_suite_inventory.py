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

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "test_inventory.py"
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
    slow = _item("test_b.py::test_slow", "test_b.py", "test_slow", ["slow", "integration"])
    observer.pytest_deselected([slow])
    observer.pytest_collection_finish(SimpleNamespace(items=items))

    report = inventory.build_report(observer, ["-m", "not slow"], 0)

    assert report["totals"]["collected"] == 5
    assert report["totals"]["selected"] == 4
    assert report["totals"]["deselected"] == 1
    assert report["modules"] == {
        "test_a.py": {"selected": 3, "deselected": 0},
        "test_b.py": {"selected": 1, "deselected": 1},
    }
    assert report["markers"]["selected"]["core"] == 2
    assert report["markers"]["selected"]["slow"] == 0
    assert report["markers"]["selected"]["perf"] == 0
    assert report["markers"]["deselected"]["slow"] == 1
    assert report["markers"]["deselected"]["integration"] == 1
    assert report["parametrize"]["major"] == [
        {"function": "test_a.py::test_p", "items": 2},
        {"function": "test_a.py::TestK::test_q", "items": 1},
    ]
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


def test_delta_is_informational_and_rendering_is_deterministic():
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
            def test_slow():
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
    out = tmp_path / "out" / "report.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    args = [
        sys.executable, str(SCRIPT), "--output", str(out), "--",
        "-q", "-p", "no:cacheprovider", "-c", str(tmp_path / "pytest.ini"),
        "--rootdir", str(tmp_path), "-m", "not slow", str(tmp_path),
    ]
    result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["exit_status"] == 0
    assert report["totals"]["selected"] == 8
    assert report["totals"]["deselected"] == 1
    assert report["modules"]["test_alpha.py"] == {"selected": 8, "deselected": 1}
    assert report["markers"]["deselected"]["slow"] == 1
    assert report["markers"]["selected"]["integration"] == 1
    assert report["markers"]["selected"]["skipif"] == 1
    assert report["parametrize"]["major"] == [
        {"function": "test_alpha.py::test_p", "items": 3},
        {"function": "test_alpha.py::TestK::test_q", "items": 2},
    ]
    assert report["skips"] == {"collection": {"no backend": 1}, "runtime": {"no hsds": 1}}
    assert report["expected_failures"]["xfailed"] == {"known": 1}
    assert report["warnings"]["by_source"]["test_alpha.py"] == {"UserWarning": 1}
