"""Regenerate or check the committed reference diagrams.

::

    python -m vaft.diagram.build            # re-render diagrams whose source changed
    python -m vaft.diagram.build --force    # re-render all of them
    python -m vaft.diagram.build --check    # verify; needs no TeX
    python -m vaft.diagram.build --index    # regenerate _index.py from the modules' EXPORTS

Freshness is judged on the generated TikZ source, not on SVG bytes: two
``dvisvgm`` releases write different (equally correct) SVG for the same
picture, so a byte comparison would fail on every machine but the last one
to render. Each SVG carries its own build record -- one comment line after
the XML declaration holding the call, the SHA-256 of the TikZ document it
was rendered from and of the SVG without that line -- so a diagram's
freshness lives in its own file and two PRs that change different diagrams
share no generated file. ``--check`` rebuilds the TikZ (pure
Python), and fails when either hash disagrees -- a stale asset, or a
hand-edited one -- or when an asset is missing, unrecorded or orphaned.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: The single manifest the records replaced: read once to migrate, then removed; never written.
LEGACY_MANIFEST = "manifest.json"

#: The generated registry ``vaft.diagram`` resolves its public names from.
INDEX = Path(__file__).with_name("_index.py")

_INDEX_HEADER = '''"""Where each public name of :mod:`vaft.diagram` lives -- generated, do not edit.

Regenerate with ``python -m vaft.diagram.build --index`` after changing a
module's ``EXPORTS``; ``python -m vaft.diagram.build --check`` fails while this
file is stale. ``LOCATIONS`` is sorted by name, so two branches that each add a
diagram touch different lines, and a conflict is resolved by rerunning the
generator: ``python vaft/diagram/build.py --index`` (run as a file, so it works
while this one holds conflict markers and ``vaft.diagram`` cannot import).
``LEGACY_ORDER`` is the ``__all__`` order from before the registry was
generated: it only ever loses names, never gains them; ``vaft.diagram`` appends
every newer name after it in sorted order.
"""
'''


def _module_exports(path: Path) -> Optional[Tuple[str, ...]]:
    """The literal top-level ``EXPORTS`` tuple of one module, read without importing it."""
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EXPORTS" for t in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, tuple) or not all(isinstance(name, str) for name in value):
                raise ValueError(f"{path.name}: EXPORTS must be a literal tuple of names")
            return value
    return None


def declared_exports(package: Optional[Path] = None) -> Dict[str, Tuple[str, ...]]:
    """Relative module name (``"._tearing"``) -> its ``EXPORTS``, for every module that declares them."""
    package = Path(package or INDEX.parent)
    found: Dict[str, Tuple[str, ...]] = {}
    for path in sorted(package.glob("*.py")):
        if path.name in {"__init__.py", "_index.py"}:
            continue
        exports = _module_exports(path)
        if exports is not None:
            found[f".{path.stem}"] = exports
    return found


def _legacy_order(index: Path) -> Tuple[str, ...]:
    """``LEGACY_ORDER`` of the committed index.

    Read from the text when the file does not parse -- it holds merge-conflict
    markers -- so that ``python vaft/diagram/build.py --index`` can repair it:
    LEGACY_ORDER never gains names, so a conflict never falls inside it.
    """
    if not index.is_file():
        return ()
    text = index.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        block = text.partition("\nLEGACY_ORDER = (\n")[2].partition("\n)")[0]
        return tuple(re.findall(r'^    "([^"]+)",$', block, flags=re.MULTILINE))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LEGACY_ORDER" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    return ()


def index_text(package: Optional[Path] = None) -> str:
    """The ``_index.py`` the current ``EXPORTS`` declarations produce.

    A name declared by two modules is an error rather than a silent winner:
    ``vaft.diagram`` could only ever resolve one of them.
    """
    package = Path(package or INDEX.parent)
    locations: Dict[str, str] = {}
    duplicates: List[str] = []
    for module, names in declared_exports(package).items():
        for name in names:
            if name in locations:
                duplicates.append(f"{name} ({locations[name]} and {module})")
            locations[name] = module
    if duplicates:
        raise ValueError("declared in more than one module's EXPORTS: " + ", ".join(duplicates))
    legacy = [name for name in _legacy_order(package / INDEX.name) if name in locations]
    lines = [_INDEX_HEADER, "LOCATIONS = {"]
    lines += [f'    "{name}": "{locations[name]}",' for name in sorted(locations)]
    lines += ["}", "", "LEGACY_ORDER = ("]
    lines += [f'    "{name}",' for name in legacy]
    lines += [")", ""]
    return "\n".join(lines)


def write_index(package: Optional[Path] = None) -> Path:
    """Rewrite ``_index.py`` from the modules' ``EXPORTS``."""
    package = Path(package or INDEX.parent)
    path = package / INDEX.name
    path.write_text(index_text(package), encoding="utf-8", newline="\n")
    return path


def index_problems(package: Optional[Path] = None) -> List[str]:
    """Why the committed ``_index.py`` disagrees with the modules' ``EXPORTS``, if it does."""
    package = Path(package or INDEX.parent)
    try:
        expected = index_text(package)
    except ValueError as exc:
        return [f"{INDEX.name}: {exc}"]
    path = package / INDEX.name
    if not path.is_file() or path.read_text(encoding="utf-8") != expected:
        return [f"{INDEX.name}: stale -- a module's EXPORTS changed; run python -m vaft.diagram.build --index"]
    return []


def _collect_canonical() -> Dict[str, Tuple[str, dict]]:
    """Every module's ``CANONICAL_ASSETS``, in first-appearance order of ``vaft.diagram.__all__``."""
    import vaft.diagram as diagram

    collected: Dict[str, Tuple[str, dict]] = {}
    for module_name in dict.fromkeys(diagram._LOCATIONS[name] for name in diagram.__all__):
        module = import_module(module_name, diagram.__name__)
        for asset, entry in getattr(module, "CANONICAL_ASSETS", {}).items():
            if asset in collected:
                raise ValueError(f"{asset} is declared twice (again in {module.__name__}.CANONICAL_ASSETS)")
            collected[asset] = entry
    return collected


def _canonical() -> Dict[str, Tuple[str, dict]]:
    """:data:`CANONICAL`, collected on first use and then the same dict object every time."""
    cached = globals().get("CANONICAL")
    if cached is None:
        cached = globals()["CANONICAL"] = _collect_canonical()
    return cached


def __getattr__(name: str):
    # CANONICAL -- asset file name -> (builder name in vaft.diagram, keyword arguments) -- is
    # collected lazily: it imports every family module, which ``import vaft.diagram.build`` must not.
    if name == "CANONICAL":
        return _canonical()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def default_output() -> Path:
    """``docs/assets/diagrams`` of the source checkout this module runs from.

    An installed package has no ``docs/`` next to it; rather than write into
    ``site-packages``, that asks for an explicit ``--output``.
    """
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file() or not (root / "docs").is_dir():
        raise SystemExit("not running from a VAFT source checkout: pass --output DIR")
    return root / "docs" / "assets" / "diagrams"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _call_text(builder: str, kwargs: dict) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in kwargs.items())
    return f"vaft.diagram.{builder}({args})"


def _diagram(builder: str, kwargs: dict):
    import vaft.diagram

    return getattr(vaft.diagram, builder)(**kwargs)


def _read_legacy_manifest(out_dir: Path) -> dict:
    path = out_dir / LEGACY_MANIFEST
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("diagrams", {})


def read_record(svg_path: Path) -> Tuple[Optional[dict], str]:
    """The build record of one committed SVG and the SVG without it (see :func:`_render.split_svg_record`)."""
    from ._render import split_svg_record

    return split_svg_record(svg_path.read_text(encoding="utf-8"))


def check(out_dir: Optional[Path] = None) -> List[str]:
    """Every way the committed assets disagree with the current source."""
    out_dir = Path(out_dir or default_output())
    problems = index_problems()
    if problems:
        # the index decides which modules are collected; checking assets against a stale one
        # reports orphans that are not, or fails to import a module that moved
        return problems
    canonical = _canonical()
    for name, (builder, kwargs) in canonical.items():
        svg = out_dir / name
        if not svg.exists():
            problems.append(f"{name}: missing")
            continue
        record, body = read_record(svg)
        if record is None:
            problems.append(f"{name}: no build record; run python -m vaft.diagram.build")
            continue
        try:
            source_sha256 = _diagram(builder, kwargs).source_sha256
        except Exception as exc:  # noqa: BLE001 -- one broken builder must not hide the report on the others
            problems.append(f"{name}: builder raised {type(exc).__name__}: {exc}")
            continue
        if source_sha256 != record.get("source_sha256"):
            problems.append(f"{name}: stale -- its TikZ source or the render recipe changed; run python -m vaft.diagram.build")
        if _sha256(body.encode("utf-8")) != record.get("svg_sha256"):
            problems.append(f"{name}: the SVG does not match its build record (edited by hand?)")
    for svg in sorted(out_dir.glob("*.svg")):
        if svg.name not in canonical:
            problems.append(f"{svg.name}: orphaned asset, not produced by the build")
    if (out_dir / LEGACY_MANIFEST).exists():
        problems.append(f"{LEGACY_MANIFEST}: obsolete since #1750 (records live in each SVG); "
                        "git rm it and run python -m vaft.diagram.build")
    return problems


def build(out_dir: Optional[Path] = None, *, force: bool = False) -> List[str]:
    """Render stale (or, with ``force``, all) canonical diagrams; return what was rendered.

    An SVG that is fresh but has no record yet (committed under the legacy
    manifest) gets its record written without re-rendering, so migrating does
    not churn every file; the legacy manifest is then removed.
    """
    from ._render import with_svg_record

    out_dir = Path(out_dir or default_output())
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy = _read_legacy_manifest(out_dir)
    written: List[str] = []
    for name, (builder, kwargs) in _canonical().items():
        diagram = _diagram(builder, kwargs)
        call = _call_text(builder, kwargs)
        svg_path = out_dir / name
        record, body = read_record(svg_path) if svg_path.exists() else (None, "")
        if record is None and name in legacy and svg_path.exists():
            # committed before per-SVG build records existed: the legacy manifest vouched for the whole file
            entry = legacy[name]
            record = {"source_sha256": entry.get("source_sha256"), "svg_sha256": entry.get("svg_sha256")}
        fresh = (
            not force
            and record is not None
            and record.get("source_sha256") == diagram.source_sha256
            and record.get("svg_sha256") == _sha256(body.encode("utf-8"))
        )
        if not fresh:
            body = diagram.svg
            written.append(name)
        text = with_svg_record(body, call, diagram.source_sha256)
        if not svg_path.exists() or svg_path.read_text(encoding="utf-8") != text:
            svg_path.write_text(text, encoding="utf-8", newline="\n")
    (out_dir / LEGACY_MANIFEST).unlink(missing_ok=True)
    return written


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vaft.diagram.build", description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="verify the committed assets; needs no TeX")
    parser.add_argument("--index", action="store_true", help="rewrite _index.py from the modules' EXPORTS")
    parser.add_argument("--force", action="store_true", help="re-render every diagram, fresh or not")
    parser.add_argument("--output", type=Path, default=None, help="asset directory (default: docs/assets/diagrams)")
    args = parser.parse_args(argv)
    if args.index:
        print(f"wrote {write_index()}")
        return 0
    if args.check:
        problems = check(args.output)
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(_canonical())} diagrams, {len(problems)} problems")
        return 1 if problems else 0
    written = build(args.output, force=args.force)
    print(f"rendered {len(written)} of {len(_canonical())} diagrams" + (f": {', '.join(written)}" if written else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
