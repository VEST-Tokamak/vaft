"""The Diagrams guide as a reader sees it, for tests that check what it says.

``docs/_guide/Diagrams.md`` is a shell: its sections live in
``docs/_includes/diagrams/NNN_<name>.md`` and Jekyll includes them in the order
``vaft.diagram.docs_catalog.guide_sections`` gives. A test that asserts a
builder, row or convention is documented reads the assembled text from here,
not the shell file.
"""

from __future__ import annotations

from pathlib import Path

from vaft.diagram.docs_catalog import GUIDE_SECTIONS_DIR, guide_sections

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "_guide" / "Diagrams.md"
#: Where the shell's include loop starts; everything before it is the page's own front matter and intro.
_LOOP = "{% comment %}"


def section_paths() -> list[Path]:
    """The section files, in page order."""
    return [ROOT / GUIDE_SECTIONS_DIR / name for name in guide_sections(ROOT)]


def guide_text() -> str:
    """The Diagrams guide with its sections expanded in place, as Markdown before Liquid."""
    shell = GUIDE.read_text(encoding="utf-8")
    head = shell.split(_LOOP, 1)[0]
    return head + "".join(path.read_text(encoding="utf-8") for path in section_paths())
