"""The diagram registry: each family module declares what it exports and which assets it owns.

``vaft.diagram`` resolves its public names from the generated ``_index.py``,
and :data:`vaft.diagram.build.CANONICAL` is collected from every module's
``CANONICAL_ASSETS``. These tests hold the declarations, the generated index
and the lazy import to each other, so a new diagram is added by editing its
own module and rerunning ``python -m vaft.diagram.build --index``.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import vaft.diagram
from vaft.diagram import _index, build

PACKAGE = Path(vaft.diagram.__file__).resolve().parent


def _top_level_names(path: Path) -> set[str]:
    """Names bound at module level: functions, classes, assignments and imports."""
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return names


def _module_path(module: str) -> Path:
    return PACKAGE / f"{module.lstrip('.')}.py"


def test_committed_index_matches_the_declared_exports():
    assert build.index_problems() == [], "run python -m vaft.diagram.build --index"
    declared = {name: module for module, names in build.declared_exports().items() for name in names}
    assert _index.LOCATIONS == declared
    assert list(_index.LOCATIONS) == sorted(_index.LOCATIONS)


def test_no_name_is_declared_twice():
    seen: dict[str, str] = {}
    twice = []
    for module, names in build.declared_exports().items():
        twice += [f"{name}: {module} repeats it" for name in names if names.count(name) > 1]
        twice += [f"{name}: {seen[name]} and {module}" for name in names if name in seen]
        seen.update(dict.fromkeys(names, module))
    assert not twice


def test_every_export_is_defined_at_module_top_level():
    missing = [
        f"{module}.{name}"
        for module, names in build.declared_exports().items()
        for name in names
        if name not in _top_level_names(_module_path(module))
    ]
    assert not missing


def test_all_is_the_legacy_order_then_new_names_sorted():
    legacy = list(_index.LEGACY_ORDER)
    assert vaft.diagram.__all__[: len(legacy)] == legacy
    assert vaft.diagram.__all__[len(legacy):] == sorted(set(_index.LOCATIONS) - set(legacy))
    assert set(vaft.diagram.__all__) == set(_index.LOCATIONS)
    assert len(set(legacy)) == len(legacy)
    # LEGACY_ORDER only shrinks, when a pre-registry name is removed: lower this count in the same
    # PR. It never grows -- new names are appended sorted -- and an emptied file would otherwise
    # pass the prefix checks above while reordering all of __all__.
    assert len(legacy) == 255
    # a layout helper, reachable but deliberately not exported
    assert "side_by_side" not in vaft.diagram.__all__
    assert vaft.diagram._LOCATIONS["side_by_side"] == "._render"


def test_every_module_with_assets_declares_exports():
    """A module with CANONICAL_ASSETS but no EXPORTS would be skipped by the build."""
    exporting = {_module_path(module).name for module in build.declared_exports()}
    owning = {
        path.name
        for path in PACKAGE.glob("*.py")
        if "CANONICAL_ASSETS" in _top_level_names(path)
    }
    assert owning <= exporting, sorted(owning - exporting)


def test_each_asset_is_drawn_by_a_builder_its_own_module_exports():
    wrong = []
    for module, names in build.declared_exports().items():
        assets = getattr(importlib.import_module(module, "vaft.diagram"), "CANONICAL_ASSETS", {})
        wrong += [f"{asset}: {builder} is not in {module}.EXPORTS" for asset, (builder, _) in assets.items()
                  if builder not in names]
    assert not wrong


def test_canonical_is_one_cached_dict_collected_from_the_modules():
    canonical = build.CANONICAL
    assert canonical is build.CANONICAL is build._canonical()
    collected = {}
    for module in build.declared_exports():
        collected.update(getattr(importlib.import_module(module, "vaft.diagram"), "CANONICAL_ASSETS", {}))
    assert canonical == collected


def test_importing_the_package_loads_only_the_index():
    code = "import sys, vaft.diagram; print(' '.join(sorted(sys.modules)))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    private = sorted(name for name in loaded if name.startswith("vaft.diagram."))
    assert private == ["vaft.diagram._index"]


def _package(tmp_path: Path, modules: dict[str, str], legacy: tuple[str, ...] = ()) -> Path:
    for name, text in modules.items():
        (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
    (tmp_path / "_index.py").write_text(f"LEGACY_ORDER = {legacy!r}\n", encoding="utf-8")
    return tmp_path


def test_index_generation_on_a_synthetic_package(tmp_path):
    package = _package(tmp_path, {
        "_b": 'EXPORTS = ("zeta", "alpha")\ndef zeta(): pass\ndef alpha(): pass\n',
        "_a": 'EXPORTS = ("mid",)\nmid = 1\n',
        "_helper": "def not_public(): pass\n",
    }, legacy=("zeta", "gone"))
    assert build.index_problems(package)  # the bootstrap file is stale
    build.write_index(package)
    assert build.index_problems(package) == []
    namespace: dict = {}
    exec((package / "_index.py").read_text(encoding="utf-8"), namespace)
    assert namespace["LOCATIONS"] == {"alpha": "._b", "mid": "._a", "zeta": "._b"}
    assert list(namespace["LOCATIONS"]) == ["alpha", "mid", "zeta"]
    assert namespace["LEGACY_ORDER"] == ("zeta",)  # a removed name leaves; nothing is appended

    (package / "_a.py").write_text('EXPORTS = ("mid", "new")\nmid = new = 1\n', encoding="utf-8")
    assert "stale" in build.index_problems(package)[0]


def test_a_name_exported_twice_is_reported(tmp_path):
    package = _package(tmp_path, {"_a": 'EXPORTS = ("x",)\n', "_b": 'EXPORTS = ("x",)\n'})
    [problem] = build.index_problems(package)
    assert "x (._a and ._b)" in problem
    with pytest.raises(ValueError):
        build.index_text(package)


def test_exports_must_be_a_literal_tuple(tmp_path):
    package = _package(tmp_path, {"_a": 'EXPORTS = ["x"]\n'})
    with pytest.raises(ValueError, match="literal tuple"):
        build.declared_exports(package)


def test_a_conflicted_index_is_repaired_by_running_build_as_a_file(tmp_path):
    """Conflict markers break ``import vaft.diagram``; ``python vaft/diagram/build.py --index`` must not need it."""
    package = _package(tmp_path, {"_a": 'EXPORTS = ("old", "x", "y")\n'}, legacy=("old",))
    build.write_index(package)
    text = (package / "_index.py").read_text(encoding="utf-8")
    conflicted = text.replace('    "x": "._a",\n', '<<<<<<< ours\n    "x": "._a",\n=======\n    "y": "._a",\n>>>>>>> theirs\n')
    (package / "_index.py").write_text(conflicted, encoding="utf-8")
    with pytest.raises(SyntaxError):
        ast.parse(conflicted)
    assert build.index_problems(package)
    build.write_index(package)
    assert (package / "_index.py").read_text(encoding="utf-8") == text  # LEGACY_ORDER survived

    # and the CLI itself runs as a plain file, without the package (and its index) importing
    completed = subprocess.run([sys.executable, "-P", str(Path(build.__file__)), "--help"],
                               capture_output=True, text=True)
    assert completed.returncode == 0 and "--index" in completed.stdout, completed.stderr
