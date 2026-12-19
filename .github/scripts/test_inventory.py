"""Opt-in inventory of what a pytest invocation collects, selects and reports.

Usage, from the repository root::

    python .github/scripts/test_inventory.py --output REPORT.json \\
        [--base PREVIOUS.json] [--top N] -- --collect-only -q -m "core and not perf"

Everything after ``--`` is passed to ``pytest.main`` unchanged, so execution
arguments work too (``-- -q -m core test``). With nothing after ``--`` the
default is a safe collection only: ``--collect-only -q test``. The script exits
with pytest's own exit status; the report is written whatever that status is.

Scope
    Independent of every gate. It is not a selector, a marker source, a
    conftest or a CI check: it registers one observer plugin for this single
    ``pytest.main(..., plugins=[observer])`` call, reads hook arguments and the
    final ``session.items``, and never filters, reorders, re-collects or marks
    an item. Nothing in it fails a build; the delta against ``--base`` is
    informational only.

Intent
    Make the shape of a selection reviewable: how many items each module
    contributes, what ``-m``/``-k`` deselected, which markers dominate, which
    parametrisations multiply the suite, what was skipped and why, and which
    warnings the run emits, so drift shows up as a diff of one JSON file.

Cost dimensions it exposes
    * item counts per module and in total (collection and runtime scale with
      them);
    * parametrize expansion per function (one definition, many items);
    * ``integration``/``perf``/``slow`` markers (network, wall clock, release
      only work) for both selected and deselected items;
    * skips, split into collection-time (module never imported/collected, e.g.
      ``importorskip``) and runtime (setup/call skipped, including a ``skipif``
      whose condition held). A ``skipif`` marker on an item is only counted as a
      marker, never as a skip. Expected failures (xfailed/xpassed) are kept
      apart from skips;
    * warnings by category and by source file (deprecation debt).

Report
    One deterministic JSON document (sorted keys, sorted lists, no timestamps).

Limitations
    * ``collected`` is ``selected + deselected``. Items removed without a
      ``pytest_deselected`` call (test/conftest.py drops the OMAS
      ``test_machine_mapping_functions`` helper this way) are invisible, so the
      figure can be lower than pytest's own "collected N items".
    * Runtime skips, expected failures and most warnings only exist when tests
      execute; under ``--collect-only`` those sections are empty.
    * Under pytest-xdist, collection happens on workers, so the controller's
      ``session.items`` (and therefore the item sections) may be empty.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTEST_ARGS = ["--collect-only", "-q", "test"]
TRACKED_MARKERS = ("core", "integration", "perf", "slow")
SCHEMA = "vaft-test-inventory/1"


def _strip_skip_prefix(text):
    text = str(text).strip()
    for prefix in ("Skipped: ", "Skipped:"):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def _report_reason(longrepr):
    """Reason text of a skipped report; its longrepr is (path, lineno, msg)."""
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return _strip_skip_prefix(longrepr[2])
    return _strip_skip_prefix(longrepr) if longrepr is not None else ""


def item_record(item):
    """Plain-data view of a collected item; reads attributes, changes nothing."""
    nodeid = item.nodeid
    module = nodeid.split("::", 1)[0]
    markers = sorted({mark.name for mark in item.iter_markers()})
    callspec = getattr(item, "callspec", None)
    originalname = getattr(item, "originalname", None) or getattr(item, "name", nodeid)
    parent = getattr(item, "parent", None)
    # The parent's node id is class-qualified for methods; deriving the
    # function from the nodeid instead would break on IDs containing "[".
    parent_id = getattr(parent, "nodeid", None) or module
    return {
        "nodeid": nodeid,
        "module": module,
        "markers": markers,
        "parametrized": callspec is not None,
        "function": f"{parent_id}::{originalname}",
    }


class InventoryObserver:
    """Read-only pytest plugin. Registered for one pytest.main call only."""

    def __init__(self):
        self.rootpath = None
        self.selected = []
        self.deselected = []
        self.collection_skips = Counter()
        self.collection_errors = 0
        self.runtime_skips = Counter()
        self.xfailed = Counter()
        self.xpassed = Counter()
        self.executed = 0
        self.warnings = []

    # -- hooks ------------------------------------------------------------
    def pytest_configure(self, config):
        self.rootpath = getattr(config, "rootpath", None)

    def pytest_deselected(self, items):
        self.deselected.extend(item_record(item) for item in items)

    def pytest_collection_finish(self, session):
        # Final selection, after every modifyitems (conftest and -m/-k).
        self.selected = [item_record(item) for item in session.items]

    def pytest_collectreport(self, report):
        if report.skipped:
            self.collection_skips[_report_reason(report.longrepr)] += 1
        elif report.failed:
            self.collection_errors += 1

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and not report.passed):
            self.executed += 1
        wasxfail = getattr(report, "wasxfail", None)
        if wasxfail is not None:
            if report.skipped:
                self.xfailed[str(wasxfail)] += 1
            elif report.passed and report.when == "call":
                self.xpassed[str(wasxfail)] += 1
            return
        if report.skipped:
            self.runtime_skips[_report_reason(report.longrepr)] += 1

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        self.warnings.append(
            {
                "category": getattr(warning_message.category, "__name__", str(warning_message.category)),
                "source": self._source(getattr(warning_message, "filename", "") or ""),
                "when": when,
            }
        )

    # -- helpers ----------------------------------------------------------
    def _source(self, filename):
        if not filename:
            return "<unknown>"
        path = Path(filename)
        if self.rootpath is not None:
            try:
                return path.resolve().relative_to(Path(self.rootpath).resolve()).as_posix()
            except (ValueError, OSError):
                pass
        parts = path.as_posix().split("site-packages/", 1)
        if len(parts) == 2:
            return "site-packages/" + parts[1]
        return path.as_posix()


def build_report(observer, pytest_args, exit_status, top=20):
    selected, deselected = observer.selected, observer.deselected

    modules = {}
    for key, records in (("selected", selected), ("deselected", deselected)):
        for rec in records:
            entry = modules.setdefault(rec["module"], {"selected": 0, "deselected": 0})
            entry[key] += 1

    def marker_counts(records):
        counts = Counter({name: 0 for name in TRACKED_MARKERS})
        for rec in records:
            counts.update(rec["markers"])
        return dict(counts)

    expansions = Counter(rec["function"] for rec in selected if rec["parametrized"])
    major = sorted(expansions.items(), key=lambda kv: (-kv[1], kv[0]))[:top]

    by_category = Counter(w["category"] for w in observer.warnings)
    by_source = {}
    for w in observer.warnings:
        cats = by_source.setdefault(w["source"], {})
        cats[w["category"]] = cats.get(w["category"], 0) + 1

    totals = {
        "collected": len(selected) + len(deselected),
        "selected": len(selected),
        "deselected": len(deselected),
        "collection_errors": observer.collection_errors,
        "collection_skips": sum(observer.collection_skips.values()),
        "runtime_skips": sum(observer.runtime_skips.values()),
        "xfailed": sum(observer.xfailed.values()),
        "xpassed": sum(observer.xpassed.values()),
        "warnings": len(observer.warnings),
        "parametrized_items": sum(expansions.values()),
        "executed": observer.executed,
    }
    return {
        "schema": SCHEMA,
        "pytest_args": list(pytest_args),
        "exit_status": int(exit_status),
        "totals": totals,
        "modules": modules,
        "markers": {"selected": marker_counts(selected), "deselected": marker_counts(deselected)},
        "parametrize": {
            "functions": len(expansions),
            "major": [{"function": name, "items": count} for name, count in major],
        },
        "skips": {
            "collection": dict(observer.collection_skips),
            "runtime": dict(observer.runtime_skips),
        },
        "expected_failures": {"xfailed": dict(observer.xfailed), "xpassed": dict(observer.xpassed)},
        "warnings": {"by_category": dict(by_category), "by_source": by_source},
        "delta": None,
    }


def compute_delta(current, base):
    """Informational change of totals and selected-marker counts; never gates."""

    def diff(cur, old):
        keys = sorted(set(cur) | set(old))
        return {
            k: {"base": old.get(k, 0), "current": cur.get(k, 0), "change": cur.get(k, 0) - old.get(k, 0)}
            for k in keys
        }

    return {
        "informational": True,
        "totals": diff(current.get("totals", {}), base.get("totals", {})),
        "selected_markers": diff(
            current.get("markers", {}).get("selected", {}),
            base.get("markers", {}).get("selected", {}),
        ),
    }


def split_argv(argv):
    """Own options before ``--``; pytest arguments after it (default if empty)."""
    if "--" in argv:
        index = argv.index("--")
        own, passthrough = argv[:index], argv[index + 1:]
    else:
        own, passthrough = argv, []
    return own, (passthrough or list(DEFAULT_PYTEST_ARGS))


def render(report):
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    own, pytest_args = split_argv(argv)
    parser = argparse.ArgumentParser(description="Opt-in pytest suite inventory (informational).")
    parser.add_argument("--output", required=True, help="path of the JSON report to write")
    parser.add_argument("--base", help="previous report; adds an informational delta")
    parser.add_argument("--top", type=int, default=20, help="parametrized functions to list")
    options = parser.parse_args(own)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    observer = InventoryObserver()
    exit_status = pytest.main(list(pytest_args), plugins=[observer])
    report = build_report(observer, pytest_args, exit_status, top=options.top)

    if options.base:
        try:
            base = json.loads(Path(options.base).read_text(encoding="utf-8"))
            report["delta"] = compute_delta(report, base)
        except (OSError, ValueError) as exc:
            report["delta"] = {"informational": True, "error": f"{type(exc).__name__}: base unreadable"}

    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(report), encoding="utf-8")
    return int(exit_status)


if __name__ == "__main__":
    sys.exit(main())
