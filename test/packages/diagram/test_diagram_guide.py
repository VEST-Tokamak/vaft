"""The Diagrams guide is a shell that includes one file per section.

``docs/_guide/Diagrams.md`` keeps its front matter and introduction, then
loops over ``guide_sections`` -- the ``NNN_<name>.md`` files of
``docs/_includes/diagrams/``, which :mod:`vaft.diagram.docs_catalog` writes
into ``_data/diagram_catalog.yml`` -- so a new section is one new file and two
PRs that each add one touch no shared line.
"""

from __future__ import annotations

import re

from _diagram_docs import GUIDE, ROOT, guide_text, section_paths

from vaft.diagram import docs_catalog

#: Headings other pages link to by their kramdown id; renaming one breaks those links.
LINKED_HEADINGS = (
    "## The VEST data platform",  # docs/index.markdown, README.md, README.ko.md
    "## Straight-field-line coordinates",
    "### Cross-domain integration: equilibrium, MHD and transport",
    "## The VAFT framework: pillars, research cycle, managed pipeline, provenance",
)


def test_the_catalog_lists_every_section_file_in_prefix_order():
    names = docs_catalog.guide_sections(ROOT)
    assert names == sorted(path.name for path in (ROOT / docs_catalog.GUIDE_SECTIONS_DIR).glob("*.md"))
    prefixes = [name.split("_", 1)[0] for name in names]
    assert len(prefixes) == len(set(prefixes)), "two sections share an order prefix"
    assert docs_catalog.documentation_snapshot()["guide_sections"] == names


def test_the_shell_is_front_matter_intro_and_the_include_loop():
    shell = GUIDE.read_text(encoding="utf-8")
    assert shell.startswith("---\n") and "permalink: /reference/diagrams/" in shell
    assert "{% for section in site.data.diagram_catalog.guide_sections %}" in shell
    assert shell.rstrip().endswith("{% endfor %}"), "content after the loop would render below the last section"
    assert not re.search(r"^#{2,3} ", shell, flags=re.MULTILINE), "a section heading belongs in a section file"


def test_each_section_opens_with_its_heading():
    for path in section_paths():
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert re.match(r"#{2,3} \S", first), f"{path.name} starts with {first!r}"


def test_the_assembled_guide_keeps_the_linked_headings():
    lines = guide_text().splitlines()
    for heading in LINKED_HEADINGS:
        assert heading in lines, heading
    # the shell includes the sections one level deep; a section including another would hide it from guide_text
    assert not [path.name for path in section_paths() if "{% include" in path.read_text(encoding="utf-8")]
