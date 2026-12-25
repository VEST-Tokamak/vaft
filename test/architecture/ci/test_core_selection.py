"""The develop gate's contract with itself.

`core` is what gates every pull request into `develop`, and it is
applied indirectly: test/core_selection.py declares a list, test/conftest.py
turns that list into markers. Two things can quietly go wrong with an
arrangement like that. A module can be renamed or deleted, leaving a dead entry
that silently removes coverage from the gate. And the marker can stop being
applied in time to matter -- `-m` filtering is itself a
``pytest_collection_modifyitems`` implementation, so if the hook ordering ever
changed, ``-m core`` would select nothing at all and the gate would go green
without running anything.

Neither failure announces itself. These tests do.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from core_selection import CORE_EXCLUDED, CORE_GLOBS, CORE_MODULES, TEST_ROOT, core_paths, globbed_modules

REPO_ROOT = TEST_ROOT.parent


def test_every_declared_module_exists():
    """A renamed or deleted module must not silently leave the gate."""
    missing = [str(path.relative_to(REPO_ROOT)) for path in core_paths() if not path.is_file()]
    assert not missing, (
        "test/core_selection.py names modules that do not exist: "
        f"{missing}. Update the list rather than leaving the gate pointing at nothing."
    )


def test_no_duplicate_entries():
    duplicates = sorted({name for name in CORE_MODULES if CORE_MODULES.count(name) > 1})
    assert not duplicates, f"declared twice in CORE_MODULES: {duplicates}"
    also_globbed = sorted(set(CORE_MODULES) & set(globbed_modules()))
    assert not also_globbed, f"listed in CORE_MODULES but already selected by CORE_GLOBS: {also_globbed}"
    paths = core_paths()
    assert len(paths) == len(set(paths))


def test_every_glob_selects_something():
    """A glob that matches nothing has quietly emptied part of the gate."""
    for pattern in CORE_GLOBS:
        assert sorted(TEST_ROOT.glob(pattern)), f"CORE_GLOBS entry {pattern!r} matches no test module"
    assert "packages/diagram/test_diagram_registry.py" in globbed_modules()


def test_every_exclusion_exists_matches_a_glob_and_says_why():
    """An exclusion that no longer matches anything is a dead line; one without a reason is unreviewable."""
    for name, reason in CORE_EXCLUDED.items():
        assert (TEST_ROOT / name).is_file(), f"CORE_EXCLUDED names {name}, which does not exist"
        assert any(Path(name).match(pattern) for pattern in CORE_GLOBS), (
            f"CORE_EXCLUDED names {name}, which no CORE_GLOBS pattern selects; drop the entry"
        )
        assert reason.strip(), f"CORE_EXCLUDED[{name!r}] needs a one-line reason"
    assert not set(CORE_EXCLUDED) & set(globbed_modules())


def test_core_marked_items_come_from_declared_modules(request):
    """`core` is applied only through core_selection.py, never in-module.

    Checks the items this run collected, so a subset invocation checks its subset.
    """
    marked = {path.resolve() for path in {item.path for item in request.session.items if item.get_closest_marker("core")}}
    declared = {path.resolve() for path in core_paths()}
    root = REPO_ROOT.resolve()
    undeclared = sorted(
        path.relative_to(root).as_posix() if path.is_relative_to(root) else f"{path} (outside {root})"
        for path in marked - declared
    )
    assert not undeclared, (
        f"{undeclared} carry pytest.mark.core but are not in test/core_selection.py. "
        "Add each to CORE_MODULES (or CORE_GLOBS) and drop its in-module core marker."
    )


def test_every_entry_is_a_test_module():
    wrong = [name for name in CORE_MODULES if not Path(name).name.startswith("test_")]
    assert not wrong, f"CORE_MODULES may only name test modules: {wrong}"


def _declared_groups() -> list[list[str]]:
    """The CORE_MODULES entries, split into the comment-headed groups of the source.

    Read from the source text because the grouping *is* comments: the point of
    the list is that a reader can see what the gate covers, and that only works
    if each group says what it protects and stays in order.
    """
    source = (TEST_ROOT / "core_selection.py").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(source) if line.startswith("CORE_MODULES"))
    groups: list[list[str]] = []
    for line in source[start + 1 :]:
        stripped = line.strip()
        if stripped == ")":
            break
        if stripped.startswith("#"):
            if groups and groups[-1]:
                groups.append([])
            continue
        entry = re.fullmatch(r'"([^"]+)",', stripped)
        if entry:
            if not groups:
                groups.append([])
            groups[-1].append(entry.group(1))
    return [group for group in groups if group]


def test_each_group_is_commented_and_sorted():
    groups = _declared_groups()
    assert groups, "no groups parsed out of CORE_MODULES"
    assert sum(len(group) for group in groups) == len(CORE_MODULES)
    unsorted = [group for group in groups if group != sorted(group)]
    assert not unsorted, (
        "each commented group in CORE_MODULES is kept sorted, so a diff to the "
        f"develop gate reads as one line: {unsorted}"
    )


def _markers_applied_in(path: Path) -> set[str]:
    """Marker names a module actually applies, read from its syntax tree.

    Parsed rather than grepped: a test module that talks *about* a marker in a
    docstring or an assertion message -- this one does -- is not applying it,
    and a substring scan cannot tell the difference.
    """
    applied = set()
    # Repository files are UTF-8. Reading them at the host locale fails on a
    # cp949 or cp1252 console the moment a source file contains a dash, which
    # is the same defect ff1359a fixed for the library.
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "mark"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "pytest"
        ):
            applied.add(node.attr)
    return applied


def test_core_excludes_slow_modules():
    """`slow` is release confidence and belongs to the main gate.

    `slow` is applied module-wide -- notebook and tutorial execution -- so
    there is nothing to salvage from such a module at this altitude: it is kept
    out of the list entirely rather than deselected in the gate expression.
    `perf` is different; see the gate-expression test below.
    """
    offenders = [
        str(path.relative_to(TEST_ROOT))
        for path in core_paths()
        if path.is_file() and "slow" in _markers_applied_in(path)
    ]
    assert not offenders, (
        f"{offenders} carry pytest.mark.slow; that is release-confidence "
        "coverage and runs on the main gate, not on every develop PR."
    )


WORKFLOW = REPO_ROOT / ".github" / "workflows" / "package-ci.yml"

#: What CI must run for the develop gate. `perf` tests assert wall-clock
#: ratios, and a job whose entire purpose is to finish in minutes is the last
#: place such a budget should be believed -- the Windows leg drops them for the
#: same reason. They are deselected here rather than excluding their modules,
#: because a module like test_formula_catalog.py is twenty API-contract tests
#: and one timing budget, and the twenty are exactly what develop wants.
GATE_EXPRESSION = 'core and not perf'


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="this branch has no Package CI workflow")
def test_the_develop_gate_runs_the_declared_expression():
    """CI must select what this module says it selects."""
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert f'-m "{GATE_EXPRESSION}"' in workflow, (
        "the core-test job in .github/workflows/package-ci.yml no longer runs "
        f'-m "{GATE_EXPRESSION}". The develop gate and this contract have to '
        "move together, or one of them is a lie."
    )


TDST_GATE = REPO_ROOT / ".github" / "scripts" / "tdst_gate.sh"
DEVELOP_RULESET = REPO_ROOT / ".github" / "rulesets" / "develop.json"


@pytest.mark.skipif(not TDST_GATE.is_file(), reason="this branch has no cluster gate")
def test_the_cluster_gate_runs_the_same_steps():
    """Both routes to `merge-gate` must run the same gate, or one is a lie."""
    commands = [
        line.strip()
        for line in TDST_GATE.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("step ")
    ]
    expected = {
        "ruff": "ruff check --select F821",
        "core": f'-m "{GATE_EXPRESSION}"',
        "build": "python -m build",
        "twine": "twine check",
        "verify_dist": "test/verify_dist.py",
        "smoke": "smoke",
    }
    for name, fragment in expected.items():
        assert any(c.startswith(f"step {name} ") and fragment in c for c in commands), (
            f".github/scripts/tdst_gate.sh has no `{name}` step running {fragment!r}; "
            "it posts the same merge-gate status as the Actions core-test + package jobs."
        )


@pytest.mark.skipif(
    not (WORKFLOW.is_file() and DEVELOP_RULESET.is_file()),
    reason="this branch has no Package CI workflow or develop ruleset",
)
def test_merge_gate_is_required_and_posted_only_after_all_gate_jobs():
    """The ruleset requires `merge-gate`; Actions posts it only after package + core-test + footprint."""
    import json

    import yaml

    rules = json.loads(DEVELOP_RULESET.read_text(encoding="utf-8"))["rules"]
    required = [
        check["context"]
        for rule in rules
        if rule["type"] == "required_status_checks"
        for check in rule["parameters"]["required_status_checks"]
    ]
    assert required == ["merge-gate"], required

    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    posting = [
        name for name, job in jobs.items()
        if any("context=merge-gate" in str(step.get("run", "")) for step in job.get("steps", []))
    ]
    assert posting == ["merge-gate"], posting
    job = jobs["merge-gate"]
    needs = job["needs"] if isinstance(job["needs"], list) else [job["needs"]]
    assert set(needs) == {"package", "core-test", "footprint"}, needs
    # The footprint guard (#207) must report on every run, or merge-gate would
    # wait on a job that never ran: no `if:`, and a checkout deep enough for
    # the merge commit's first parent.
    footprint = jobs["footprint"]
    assert "if" not in footprint, footprint.get("if")
    checkout = next(step for step in footprint["steps"] if "actions/checkout" in str(step.get("uses", "")))
    depth = int(checkout.get("with", {}).get("fetch-depth", 1))
    assert depth == 0 or depth >= 2, depth
    assert "footprint_guard.py --base HEAD^1 --head HEAD" in " ".join(str(st.get("run", "")) for st in footprint["steps"])
    # The cluster route posts the same status, so it runs the same guard.
    tdst = (REPO_ROOT / ".github" / "scripts" / "tdst_gate.sh").read_text(encoding="utf-8")
    assert "footprint_guard.py --base HEAD^1 --head HEAD" in tdst
    # Without a status function, `if:` is ANDed with success(): a failed,
    # cancelled or skipped need skips the job. Any of these would post anyway.
    condition = str(job.get("if", ""))
    for function in ("always()", "failure()", "cancelled()"):
        assert function not in condition, f"merge-gate job `if:` contains {function}"
    run = " ".join(str(step.get("run", "")) for step in job["steps"])
    assert "state=success" in run and "state=failure" not in run


def test_core_marker_is_registered():
    """`pytest -m core` must be a documented selector, not an unknown mark."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"core: ' in pyproject, "register the `core` marker in pyproject.toml"


def test_dash_m_core_selects_the_declared_modules_and_nothing_else():
    """The gate is only real if the marker is applied before `-m` filters.

    Collected over a listed core module, a glob-selected one, a non-core
    module and a glob-excluded one rather than the whole suite: importing 240
    test modules a second time would cost the gate
    more than this check is worth, and the ordering question the test exists to
    answer is answered just as well by four files.
    """
    inside = "architecture/test_import.py"
    globbed = "packages/diagram/test_diagram_registry.py"
    outside = "packages/data/test_aeqdsk.py"
    excluded = "packages/diagram/test_diagram_side_by_side.py"
    assert inside in CORE_MODULES, f"{inside} is the core control; pick another"
    assert globbed in globbed_modules(), f"{globbed} is the glob-selected control; pick another"
    assert outside not in CORE_MODULES, f"{outside} is the non-core control; pick another"
    assert excluded in CORE_EXCLUDED, f"{excluded} is the excluded-by-glob control; pick another"
    assert (TEST_ROOT / outside).is_file()

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            GATE_EXPRESSION,
            f"test/{inside}",
            f"test/{globbed}",
            f"test/{outside}",
            f"test/{excluded}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    collected = [
        line for line in completed.stdout.splitlines() if "::" in line and line.startswith("test/")
    ]
    assert collected, (
        "`-m core` selected nothing from a core module. The marker is being "
        "applied after `-m` filtering, so the develop gate would run an empty "
        f"suite:\n{completed.stdout}"
    )
    selected = {line.split("::")[0] for line in collected}
    assert f"test/{globbed}" in selected, f"`-m core` missed the glob-selected {globbed}"
    strays = sorted(selected - {f"test/{inside}", f"test/{globbed}"})
    assert not strays, f"`-m core` selected modules that are not declared core: {strays}"
