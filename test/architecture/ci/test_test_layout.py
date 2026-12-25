"""Every test module sits under the folder of what it checks.

The rule is written in CONTRIBUTING.md, "Where a test goes". A module left
directly under ``test/`` still runs, so nothing else would notice it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core_selection import TEST_ROOT

REPO_ROOT = TEST_ROOT.parent

#: Test folders named after a repository folder.
MIRRORED = {"packages": "vaft", "workflow": "workflow", "docs": "docs", "notebooks": "notebooks",
            "tutorials": "tutorials", "install": "install"}
#: Test folders for checks that belong to no single repository folder.
CROSS_CUTTING = {"architecture", "contracts", "integration"}


def misplaced(modules: list[str], repo: Path) -> list[str]:
    """The modules, relative to ``test/``, that the layout rule has no place for."""
    bad = []
    for name in modules:
        top, *rest = Path(name).parts
        if top in CROSS_CUTTING:
            continue
        if top not in MIRRORED or not rest:
            bad.append(name)
        elif top in ("packages", "workflow"):
            owner = repo / MIRRORED[top] / rest[0]
            if len(rest) < 2 or not (owner.is_dir() or (top == "packages" and owner.with_suffix(".py").is_file())):
                bad.append(name)
    return bad


def test_every_module_sits_with_what_it_checks():
    modules = sorted(path.relative_to(TEST_ROOT).as_posix() for path in TEST_ROOT.rglob("test_*.py"))
    assert modules
    assert not misplaced(modules, REPO_ROOT), (
        "move these to the folder of what they check (CONTRIBUTING.md, 'Where a test goes'): "
        f"{misplaced(modules, REPO_ROOT)}"
    )


def test_the_mirrored_folders_exist():
    assert not [folder for folder in MIRRORED.values() if not (REPO_ROOT / folder).is_dir()]


@pytest.mark.parametrize("name", ["test_new.py", "domains/plot/test_new.py", "packages/test_new.py",
                                  "packages/no_such_package/test_new.py", "workflow/no_such_workflow/test_new.py"])
def test_a_misplaced_module_is_reported(name):
    assert misplaced([name], REPO_ROOT) == [name]
