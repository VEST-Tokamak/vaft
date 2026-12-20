"""Opt-in inventory of what one pytest invocation collects, selects and reports.

Usage, from the repository root::

    python .github/scripts/test_inventory.py --output REPORT.json \\
        [--base PREVIOUS.json] [--top N] -- --collect-only -q -m "core and not perf"

Arguments after ``--`` go to ``pytest.main`` unchanged (default:
``--collect-only -q test``). The exit status is pytest's own; the report is
always written, and a bad ``--base`` only yields ``delta.error``.

Scope: a read-only observer plugin for this single call. It never filters,
reorders or marks items, is not a gate and fails nothing.

Intent: make a selection reviewable as one deterministic JSON diff: module
sizes, what ``-m``/``-k`` deselected, marker mix, parametrisation, skips and
warnings.

Cost: counts cover the whole collected population (selected + deselected):
modules ranked by size, parametrize expansion per (class-qualified) function,
``integration``/``perf``/``slow`` markers, collection vs runtime skips (a
``skipif`` marker is a marker, not a skip), xfail/xpass and warnings by
category and source. Selected-only figures sit beside the collected ones.

Limitations: items dropped without ``pytest_deselected`` (e.g. the OMAS helper
removed by test/conftest.py) are invisible, so ``collected`` can be below
pytest's "collected N items"; only ``Function`` items with a ``callspec``
count as parametrized; skips, xfails and most warnings need execution, not
``--collect-only``; under pytest-xdist the controller may see no items.

Timings (``--timings``, off by default; without it no durations are read or
accumulated and the report is unchanged): adds an informational ``timings``
section summing pytest's own ``report.duration`` seconds per module (nodeid
before ``::``) and phase (setup/call/teardown), with the number of reports
observed. Sums are rounded only after accumulation. Skipped and xfailed reports
count, including setup skips that have no call phase; phases never reported are
absent, never zero. Aggregation covers reported phases only: collection time,
session overhead outside those phases and wall clock are excluded, so it is
empty under ``--collect-only``. Plugin hooks that run inside a phase are part of
that phase's duration. ``--base`` delta does not compare timings.
Informational only: no threshold or gate.

Parameter path (one optional ``--parameter-path REL/PATH`` before ``--``; off
by default): adds an informational ``parameter_path`` section counting selected
and deselected parametrized items whose whole node ID equals their
class-qualified function plus ``[REL/PATH]``. Only slash-separated relative
paths of two or more ``[A-Za-z0-9._-]`` components (no ``.``/``..``) are
supported; others report ``unsupported`` without echoing the input. No path
resolution, case folding or filesystem read. One occurrence is
``unique_label`` (with its node ID), none ``unmatched``, more ``ambiguous``. A
literal ID label cannot establish that a file exists, was read, is owned or is
sufficiently tested, and this is not a selection argument.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from numbers import Real
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTEST_ARGS = ["--collect-only", "-q", "test"]
TRACKED_MARKERS = ("core", "integration", "perf", "slow")
SCHEMA = "vaft-test-inventory/2"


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
    originalname = getattr(item, "originalname", None) or getattr(item, "name", nodeid)
    # The parent's node id is class-qualified for methods; deriving the
    # function from the nodeid instead would break on IDs containing "[".
    parent_id = getattr(getattr(item, "parent", None), "nodeid", None) or module
    return {
        "nodeid": nodeid,
        "module": module,
        "markers": sorted({mark.name for mark in item.iter_markers()}),
        "parametrized": getattr(item, "callspec", None) is not None,
        "function": f"{parent_id}::{originalname}",
    }


class InventoryObserver:
    """Read-only pytest plugin. Registered for one pytest.main call only."""

    def __init__(self, timings=False):
        self.timings = bool(timings)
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
        self.durations = {}  # (module, phase) -> [raw seconds sum, observations]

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
        if self.timings:
            self._accumulate_duration(report)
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

    def _accumulate_duration(self, report):
        duration, nodeid = getattr(report, "duration", None), getattr(report, "nodeid", None)
        if isinstance(duration, Real) and not isinstance(duration, bool) and nodeid is not None:
            slot = self.durations.setdefault((nodeid.split("::", 1)[0], report.when), [0.0, 0])
            slot[0] += duration
            slot[1] += 1

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        category = warning_message.category
        self.warnings.append(
            {
                "category": getattr(category, "__name__", str(category)),
                "source": self._source(getattr(warning_message, "filename", "") or ""),
                "when": when,
            }
        )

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


def _ranked(counter, top):
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top, 0)]


def timings_section(observer):
    """Per-module, per-phase pytest durations; rounded after summing."""
    modules = {}
    for (module, phase), (seconds, count) in sorted(observer.durations.items()):
        modules.setdefault(module, {})[phase] = {"seconds": round(seconds, 6), "count": count}
    return {
        "informational": True,
        "source": "pytest report.duration",
        "excludes": ["collection", "wall clock"],
        "modules": modules,
    }


def parameter_path_section(observer, path):
    """Count exact pytest ID labels only; they do not establish file access or coverage."""
    result = {"informational": True, "basis": "literal pytest parameter ID"}
    parts = path.split("/")
    if len(parts) < 2 or any(part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in parts):
        return dict(result, status="unsupported")
    result["path"] = path
    hits = []
    for group in ("selected", "deselected"):
        matches = [
            rec["nodeid"] for rec in getattr(observer, group)
            if rec["parametrized"] and rec["nodeid"] == f"{rec['function']}[{path}]"
        ]
        result[group] = len(matches)
        hits.extend(matches)
    if len(hits) == 1:
        return dict(result, status="unique_label", nodeid=hits[0])
    return dict(result, status="ambiguous" if hits else "unmatched")


def build_report(observer, pytest_args, exit_status, top=20):
    selected, deselected = observer.selected, observer.deselected
    population = selected + deselected

    modules = {}
    for key, records in (("selected", selected), ("deselected", deselected)):
        for rec in records:
            entry = modules.setdefault(rec["module"], {"selected": 0, "deselected": 0})
            entry[key] += 1
    largest = _ranked(Counter({m: c["selected"] + c["deselected"] for m, c in modules.items()}), top)

    def marker_counts(records):
        counts = Counter({name: 0 for name in TRACKED_MARKERS})
        for rec in records:
            counts.update(rec["markers"])
        return dict(counts)

    expansions = Counter(rec["function"] for rec in population if rec["parametrized"])
    selected_expansions = Counter(rec["function"] for rec in selected if rec["parametrized"])

    by_category = Counter(w["category"] for w in observer.warnings)
    by_source = {}
    for w in observer.warnings:
        cats = by_source.setdefault(w["source"], {})
        cats[w["category"]] = cats.get(w["category"], 0) + 1

    totals = {
        "collected": len(population),
        "selected": len(selected),
        "deselected": len(deselected),
        "modules": len(modules),
        "collection_errors": observer.collection_errors,
        "collection_skips": sum(observer.collection_skips.values()),
        "runtime_skips": sum(observer.runtime_skips.values()),
        "xfailed": sum(observer.xfailed.values()),
        "xpassed": sum(observer.xpassed.values()),
        "warnings": len(observer.warnings),
        "parametrized_items": sum(expansions.values()),
        "parametrized_selected": sum(selected_expansions.values()),
        "executed": observer.executed,
    }
    return {
        "schema": SCHEMA,
        "pytest_args": list(pytest_args),
        "exit_status": int(exit_status),
        "totals": totals,
        "modules": modules,
        "largest_modules": [
            {"module": name, "collected": count, **modules[name]} for name, count in largest
        ],
        "markers": {"selected": marker_counts(selected), "deselected": marker_counts(deselected)},
        "parametrize": {
            "functions": len(expansions),
            "major": [
                {"function": name, "items": count, "selected": selected_expansions[name]}
                for name, count in _ranked(expansions, top)
            ],
        },
        "skips": {
            "collection": dict(observer.collection_skips),
            "runtime": dict(observer.runtime_skips),
        },
        "expected_failures": {"xfailed": dict(observer.xfailed), "xpassed": dict(observer.xpassed)},
        "warnings": {"by_category": dict(by_category), "by_source": by_source},
        "delta": None,
    }


def _numeric_map(value, where):
    """A {name: number} mapping from a base report, else ValueError."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(v, Real) and not isinstance(v, bool) for v in value.values()
    ):
        raise ValueError(f"base {where} is not a mapping of numbers")
    return value


def compute_delta(current, base):
    """Informational change of totals and selected-marker counts; never gates.

    Raises ValueError when ``base`` is not a report-shaped mapping.
    """
    if not isinstance(base, dict):
        raise ValueError("base is not a JSON object")
    markers = base.get("markers", {})
    if not isinstance(markers, dict):
        raise ValueError("base markers is not a JSON object")
    old_totals = _numeric_map(base.get("totals"), "totals")
    old_markers = _numeric_map(markers.get("selected"), "markers.selected")

    def diff(cur, old):
        return {
            k: {"base": old.get(k, 0), "current": cur.get(k, 0), "change": cur.get(k, 0) - old.get(k, 0)}
            for k in sorted(set(cur) | set(old))
        }

    return {
        "informational": True,
        "totals": diff(current["totals"], old_totals),
        "selected_markers": diff(current["markers"]["selected"], old_markers),
    }


def load_delta(current, base_path):
    """Delta against the report at ``base_path``; any read/shape problem becomes an error entry."""
    try:
        base = json.loads(Path(base_path).read_text(encoding="utf-8"))
        return compute_delta(current, base)
    except (OSError, ValueError, RecursionError) as exc:
        return {"informational": True, "error": f"{type(exc).__name__}: base unusable"}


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
    parser.add_argument("--top", type=int, default=20, help="modules and parametrized functions to list")
    parser.add_argument(
        "--timings", action="store_true",
        help="add informational per-module setup/call/teardown durations (excludes collection)",
    )
    parser.add_argument(
        "--parameter-path", metavar="REL/PATH",
        help="report informational counts of parametrized items whose literal pytest ID label is "
        "REL/PATH; cannot show a file exists, was read, is owned or is covered; not a selector",
    )
    options = parser.parse_args(own)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    observer = InventoryObserver(timings=options.timings)
    exit_status = pytest.main(list(pytest_args), plugins=[observer])
    report = build_report(observer, pytest_args, exit_status, top=options.top)
    if options.timings:
        report["timings"] = timings_section(observer)
    if options.parameter_path is not None:
        report["parameter_path"] = parameter_path_section(observer, options.parameter_path)
    if options.base:
        report["delta"] = load_delta(report, options.base)

    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(report), encoding="utf-8")
    return int(exit_status)


if __name__ == "__main__":
    sys.exit(main())
