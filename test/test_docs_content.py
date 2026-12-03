"""Documentation-source checks that need neither Ruby nor a built site.

``scripts/validate_docs.rb`` is the full gate, but it needs Jekyll, a rendered
``_site`` and a Ruby toolchain, so it cannot run in the pytest job that gates
merges.  Everything it checks about the *source* -- navigation, redirects,
resource references, notebook inventory, artifact checksums, provenance markers
-- is checked here instead, in plain Python, so documentation drift fails a
normal ``pytest -q`` on the branch that caused it.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="this branch has no docs/ directory")


def _data(name: str):
    return yaml.safe_load((DOCS / "_data" / name).read_text(encoding="utf-8"))


def _front_matter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"\A---\s*\n(.*?)\n---", text, re.S)
    return yaml.safe_load(match.group(1)) if match else {}


def _pages() -> list[Path]:
    return sorted(DOCS.glob("_guide/*.md")) + sorted(DOCS.glob("_pages/*.md"))


def _canonical_urls() -> set[str]:
    return {
        item["url"]
        for section in _data("navigation.yml")["sections"]
        for item in section["items"]
    }


# --- front matter ------------------------------------------------------------


def _hash_truncates_front_matter_value(line: str) -> bool:
    """True when an unquoted ``#`` in this ``key: value`` line makes YAML drop part of the value."""
    pair = re.match(r"^\s*(?:- )?[A-Za-z_][\w-]*:\s+(\S.*?)\s*$", line)
    if not pair:
        return False
    raw = pair.group(1)
    if not (" #" in raw or raw.startswith("#")) or raw[0] in "\"'":
        return False
    parsed = yaml.safe_load(f"key: {raw}")["key"]
    return parsed is None or len(str(parsed)) < len(raw)


@pytest.mark.parametrize(
    "line, truncated",
    [
        ("status: pending (issue #1803)", True),
        ("status: #1803 pending", True),  # a leading `#` comments the whole value away: None
        ("status: '#1803 pending'", False),
        ('status: "pending (issue #1803)"', False),
        ("status: pending#1803", False),  # `#` without a preceding space is not a comment
        ("# a comment line", False),
    ],
)
def test_the_front_matter_hash_check_catches_leading_and_trailing_comments(line, truncated):
    # cold review 0.8.0 delta-absorb-19-docs F4: `#` at the start of a value was skipped
    assert _hash_truncates_front_matter_value(line) is truncated


def test_front_matter_values_are_not_truncated_by_a_hash_comment():
    """An unquoted `` #`` starts a YAML comment, so ``(issue #156)`` renders as ``(issue``."""
    truncated = []
    for page in _pages():
        match = re.match(r"\A---\s*\n(.*?)\n---", page.read_text(encoding="utf-8"), re.S)
        if not match:
            continue
        yaml.safe_load(match.group(1))  # the whole block must still parse
        for number, line in enumerate(match.group(1).splitlines(), start=2):
            if _hash_truncates_front_matter_value(line):
                truncated.append(f"{page.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not truncated, "quote these front-matter values; '#' cuts them short:\n" + "\n".join(truncated)


def test_diagram_guide_sections_are_plain_fragments():
    """The Diagrams guide's sections are included into one page, so none may carry its own front matter.

    Jekyll does not strip front matter from an include: a fragment that opened
    with ``---`` would print its YAML into the middle of the guide.
    """
    sections = sorted(DOCS.glob("_includes/diagrams/*.md"))
    assert sections, "docs/_includes/diagrams/ holds no sections"
    assert not [p.name for p in sections if p.read_text(encoding="utf-8").startswith("---")]
    assert not [p.name for p in sections if not re.fullmatch(r"\d{3}_[a-z0-9_]+\.md", p.name)]


# --- stale branch-state claims -----------------------------------------------


def test_the_inference_page_does_not_call_the_merged_zeff_chain_unmerged():
    # cold review 0.8.0 delta-absorb-17 species-docs F5: the resistive Z_eff chain (resolve_radial_composition with
    # normalization="resistive_closure") merged before the page landed
    page = (DOCS / "_guide" / "Plasma_parameter_inference.md").read_text(encoding="utf-8")
    assert "Not on `develop` yet" not in page and "in progress" not in page.lower()
    assert 'normalization="resistive_closure"' in page


# --- navigation and redirects ------------------------------------------------


def test_navigation_ids_and_urls_are_unique():
    items = [item for s in _data("navigation.yml")["sections"] for item in s["items"]]
    for field in ("id", "url"):
        values = [item[field] for item in items]
        duplicates = sorted({v for v in values if values.count(v) > 1})
        assert not duplicates, f"duplicate navigation {field}: {duplicates}"


def test_navigation_sections_are_distinct_and_populated():
    """Thematic sections: unique ids and titles, none empty, flat items."""
    sections = _data("navigation.yml")["sections"]
    for field in ("id", "title"):
        values = [section[field] for section in sections]
        duplicates = sorted({v for v in values if values.count(v) > 1})
        assert not duplicates, f"duplicate navigation section {field}: {duplicates}"
    empty = [section["id"] for section in sections if not section.get("items")]
    assert not empty, f"navigation sections without items: {empty}"
    for section in sections:
        for item in section["items"]:
            assert set(item) == {"id", "title", "url"}, (section["id"], item)


def test_every_navigation_target_has_a_page():
    """Each canonical URL is produced by a permalink somewhere in the source."""
    permalinks = {
        front.get("permalink")
        for front in (_front_matter(p) for p in _pages())
        if front.get("permalink")
    }
    missing = sorted(_canonical_urls() - permalinks)
    assert not missing, f"navigation points at URLs no page claims: {missing}"


#: Pages a hub page links to rather than the sidebar: the per-package API
#: pages and the per-module formula and process references.
HUB_CHILD_PREFIXES = ("/reference/api/", "/reference/formula/", "/reference/process/")


def test_every_rendered_guide_page_is_reachable_from_the_navigation():
    """The converse of the test above: a new page that is not declared is unreachable.

    ``Fluctuation_coherence.md`` shipped with a permalink and a layout but no
    navigation entry, so the only way to the page was to know its URL (cold
    review 0.8.0 delta-absorb-16 diagram-docs F3).  Redirect stubs render no
    body and the hub children are linked from their hub, so both are exempt.
    """
    urls = _canonical_urls()
    undeclared = sorted(
        f"{page.relative_to(ROOT)} -> {front['permalink']}"
        for page in sorted(DOCS.glob("_guide/*.md"))
        if (front := _front_matter(page)).get("permalink")
        and front.get("layout") != "redirect"
        and not front["permalink"].startswith(HUB_CHILD_PREFIXES)
        and front["permalink"] not in urls
    )
    assert not undeclared, (
        "guide pages missing from docs/_data/navigation.yml:\n  " + "\n  ".join(undeclared)
    )


def test_page_migrations_are_unique_and_canonical():
    migrations = _data("page_migrations.yml")
    legacy = [m["legacy_url"] for m in migrations]
    assert len(legacy) == len(set(legacy)), "duplicate legacy_url in page_migrations.yml"
    # A renamed hub child (a per-module reference page) is canonical too,
    # when a page claims it: hubs link their children, the sidebar does not.
    hub_children = {
        front["permalink"]
        for front in (_front_matter(p) for p in _pages())
        if str(front.get("permalink", "")).startswith(HUB_CHILD_PREFIXES) and front.get("layout") != "redirect"
    }
    canonical = _canonical_urls() | hub_children
    stray = sorted(m["canonical_url"] for m in migrations if m["canonical_url"] not in canonical)
    assert not stray, f"migrations point at non-canonical URLs: {stray}"


def test_every_redirect_page_is_declared_as_a_migration():
    declared = {m["legacy_url"] for m in _data("page_migrations.yml")}
    sources = sorted(DOCS.glob("_redirects/*.md")) + sorted(DOCS.glob("_guide/*.md"))
    sources += [DOCS / "guide/Examples.md"]
    unaccounted = sorted(
        front["permalink"]
        for front in (_front_matter(p) for p in sources if p.is_file())
        # A redirect without a permalink redirects nothing; the Ruby validator
        # drops those too.
        if front.get("layout") == "redirect"
        and front.get("permalink")
        and front["permalink"] not in declared
    )
    assert not unaccounted, f"redirect pages missing from page_migrations.yml: {unaccounted}"


# --- prose that restates the code ---------------------------------------------

NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"]


def test_the_installation_page_counts_the_extras_it_tabulates():
    """"six extras" over an eight-row table (cold review 0.8.0 docs-and-tutorials F2).

    The count is compared with ``pyproject.toml``, not with the table alone, so
    adding an extra without a row fails here as well as in
    test_readme_consistency (which only checks that every name is mentioned).
    """
    tomllib = pytest.importorskip("tomllib")  # absent on Python 3.10
    extras = list(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"])
    text = (DOCS / "_guide" / "Installation.md").read_text(encoding="utf-8")
    match = re.search(r"The project defines (\w+) extras", text)
    assert match, "Installation.md no longer states how many extras there are"
    assert match.group(1) == NUMBER_WORDS[len(extras)], (
        f"Installation.md says {match.group(1)!r} extras; pyproject.toml defines {len(extras)}: {extras}"
    )
    rows = re.findall(r"^\| `([A-Za-z0-9_]+)` \| .* \| .* \|$", text, re.M)
    assert sorted(rows) == sorted(extras), f"the extras table lists {rows}, pyproject.toml {extras}"


def test_the_machine_mapping_coverage_table_names_files_that_exist():
    """``pulse_schedule.py`` for a package (cold review 0.8.0 docs-and-tutorials F6)."""
    text = (DOCS / "_guide" / "Machine_mapping.md").read_text(encoding="utf-8")
    section = text.split("# Coverage: which IDS, which module", 1)[1]
    rows = re.findall(r"^\| `([a-z_]+)` \| `([A-Za-z0-9_/.]+)` \|", section, re.M)
    assert len(rows) >= 10, "the coverage table moved or changed shape"
    missing = [f"{ids}: {file}" for ids, file in rows if not (ROOT / "vaft" / "machine_mapping" / file).is_file()]
    assert not missing, f"Machine_mapping.md names files vaft/machine_mapping/ does not have: {missing}"


# --- resource references -----------------------------------------------------


def test_resource_references_resolve():
    resources = _data("resources.yml")
    kinds = {
        "notebooks": resources["notebooks"],
        "api": resources["api"],
        "data_sources": resources["data_sources"],
        "outputs": _data("notebook_outputs.yml")["outputs"],
    }
    problems = []
    for page in _pages():
        for kind, ids in (_front_matter(page).get("related") or {}).items():
            if kind not in kinds:
                continue
            for identifier in ids or []:
                if identifier not in kinds[kind]:
                    problems.append(f"{page.name}: unknown {kind} resource {identifier!r}")
    assert not problems, problems


def test_notebook_resources_point_at_real_notebooks():
    missing = [
        f"{identifier}: {notebook['path']}"
        for identifier, notebook in _data("resources.yml")["notebooks"].items()
        if not (ROOT / notebook["path"]).is_file()
    ]
    assert not missing, f"resources.yml names notebooks that do not exist: {missing}"


def test_notebook_inventory_matches_this_branch():
    """The Examples page lists exactly the notebooks the branch actually has.

    This drifted by seven notebooks before the site moved into the repository,
    because the check could only run against a checkout that was not there.
    """
    listed = set(re.findall(r"[A-Za-z0-9_]+\.ipynb", (DOCS / "_guide/Examples.md").read_text(encoding="utf-8")))
    actual = {p.name for p in (ROOT / "notebooks").glob("*.ipynb")}
    assert sorted(actual - listed) == [], "notebooks missing from the inventory"
    assert sorted(listed - actual) == [], "inventory names notebooks that do not exist"


# --- published outputs and their provenance ----------------------------------

LEGACY = "legacy-unreproducible"


def _outputs():
    return _data("notebook_outputs.yml")


def test_published_artifacts_match_their_checksums():
    """The images are the part that is still verifiable, so they stay verified."""
    problems = []
    for identifier, output in _outputs()["outputs"].items():
        for artifact in output.get("artifacts") or []:
            path = DOCS / artifact["path"]
            if not path.is_file():
                problems.append(f"{identifier}: missing artifact {artifact['path']}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != artifact["sha256"]:
                problems.append(f"{identifier}: {artifact['path']} does not match its checksum")
    assert not problems, problems


def test_every_output_names_the_notebook_it_came_from():
    missing = [
        f"{identifier}: {output['notebook_path']}"
        for identifier, output in _outputs()["outputs"].items()
        if not (ROOT / output["notebook_path"]).is_file()
    ]
    assert not missing, missing


def test_legacy_outputs_say_why_and_where_it_is_tracked():
    provenance = _outputs()
    legacy = {i: o for i, o in provenance["outputs"].items() if o.get("verification") == LEGACY}
    if not legacy:
        pytest.skip("no legacy outputs on this branch")
    assert provenance.get("provenance_status") == LEGACY, (
        "outputs are marked legacy but the file is not"
    )
    assert str(provenance.get("provenance_reason", "")).strip(), "legacy provenance needs a reason"
    assert provenance.get("provenance_issue"), "legacy provenance needs an issue number"
    for identifier, output in legacy.items():
        assert str(output.get("verification_reason", "")).strip(), f"{identifier}: no reason"
        assert output.get("verification_issue"), f"{identifier}: no issue number"


def test_outputs_that_are_not_legacy_still_match_their_notebooks():
    """A newly published output has to be genuinely reproducible."""
    problems = []
    for identifier, output in _outputs()["outputs"].items():
        if output.get("verification") == LEGACY:
            continue
        notebook = ROOT / output["notebook_path"]
        if not notebook.is_file():
            problems.append(f"{identifier}: notebook missing")
            continue
        if hashlib.sha256(notebook.read_bytes()).hexdigest() != output["notebook_sha256"]:
            problems.append(
                f"{identifier}: notebook checksum does not match; either regenerate the "
                f"output or mark it {LEGACY} with a reason and an issue"
            )
    assert not problems, problems


# --- configuration -----------------------------------------------------------


def _config(name: str) -> dict:
    return yaml.safe_load((DOCS / name).read_text(encoding="utf-8"))


def test_the_develop_overlay_changes_only_what_it_must():
    overlay = _config("_config.develop.yml")
    assert overlay["baseurl"] == "/vaft/develop"
    assert overlay["track"] == "development"
    assert overlay["noindex"] is True
    assert overlay["stable_url"] == "/vaft/"
    allowed = set(_config("_config.yml")) | {"track", "track_label", "noindex", "stable_url"}
    assert set(overlay) <= allowed, f"overlay introduces unknown keys: {set(overlay) - allowed}"


def test_the_site_config_excludes_tooling():
    """Anything that is not content must not be copied into the published tree."""
    excluded = set(_config("_config.yml")["exclude"])
    required = {
        "scripts", "build.py", "generators.yml", "Gemfile", "Gemfile.lock",
        "package.json", "package-lock.json", "playwright.config.js", "README.md",
        "vendor", "tests", "node_modules",
    }
    assert required <= excluded, f"not excluded from the build: {sorted(required - excluded)}"


def test_the_inert_remote_theme_is_gone():
    """It named a theme that is in neither the plugin list nor the Gemfile.

    Leaving it invites someone to restore it over the vendored layouts, which
    are locally modified and which the whole site depends on.
    """
    assert "remote_theme" not in _config("_config.yml")


def test_generators_declare_modules_this_branch_has():
    import importlib.util

    generators = yaml.safe_load((DOCS / "generators.yml").read_text(encoding="utf-8"))["generators"]
    assert generators, "generators.yml declares nothing"
    for generator in generators:
        assert importlib.util.find_spec(generator["module"]), (
            f"generators.yml declares {generator['module']}, which this branch does not ship"
        )
        assert generator["output"].startswith("_data/")


def test_generated_data_is_not_committed():
    """The snapshots embed checksums of the library, so committing them means
    every change to the library silently makes the site stale."""
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files", "docs/_data"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    generated = {
        "docs/" + g["output"]
        for g in yaml.safe_load((DOCS / "generators.yml").read_text(encoding="utf-8"))["generators"]
    } | {"docs/_data/provenance.yml"}
    committed = sorted(generated.intersection(tracked))
    assert not committed, f"generated data is committed: {committed}"


def test_visual_baselines_still_point_at_canonical_pages():
    """The Playwright suite is manual-only now, so nothing else notices it rot."""
    spec = DOCS / "tests/visual/docs.spec.js"
    if not spec.is_file():
        pytest.skip("visual suite is not part of this branch")
    canonical = _canonical_urls()
    referenced = set(re.findall(r"'(/vaft/[^']+)'", spec.read_text(encoding="utf-8")))
    stale = sorted(url[len("/vaft"):] for url in referenced
                   if url[len("/vaft"):] not in canonical)
    assert not stale, f"visual specs assert on URLs that are no longer canonical: {stale}"


@pytest.mark.parametrize(
    "spec",
    sorted((DOCS / "tests/visual").glob("*.spec.js")),
    ids=lambda spec: spec.name,
)
def test_visual_specs_parse(spec):
    """Every Playwright spec must at least parse.

    Nothing in CI runs the visual suite, so a spec that does not parse (a
    merge once dropped a closing ``});`` in ``graphs.spec.js``) only surfaces
    when someone runs ``npm run test:visual`` by hand, and then it takes every
    test in that file down with it.  ``node --check`` is the cheapest gate.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH")
    result = subprocess.run([node, "--check", str(spec)], capture_output=True, text=True)
    assert result.returncode == 0, f"{spec.relative_to(ROOT)} does not parse:\n{result.stderr}"


@pytest.mark.parametrize(
    "page",
    sorted((DOCS / "_guide").glob("Formula_reference_*.md"))
    + sorted((DOCS / "_guide").glob("Process_reference_*.md")),
    ids=lambda page: page.name,
)
def test_reference_category_pages_use_the_shared_template(page):
    """A category page is front matter plus the shared include, nothing else.

    The body used to be one Liquid template copied into every page; a new
    category copied from an old page would bring the unstyled layout back.
    """
    kind = "formula" if page.name.startswith("Formula_") else "process"
    category = page.stem.split("_reference_", 1)[1]
    body = page.read_text(encoding="utf-8").split("\n---\n", 1)[1]
    assert body.strip() == (
        f'{{% include reference/category.html kind="{kind}" category="{category}" %}}'
    )


def test_every_formula_category_with_functions_has_a_reference_page():
    """The API and diagram indexes link ``/reference/formula/<category>/`` for every listed function.

    A new submodule registered in the catalog without its page only failed
    the Docs build's link check (#2562), after merge-gate had already passed.
    """
    from vaft.formula.catalog import categories

    missing = [c.name for c in categories() if c.count
               and not (DOCS / "_guide" / f"Formula_reference_{c.name}.md").is_file()]
    assert not missing, f"formula categories without docs/_guide/Formula_reference_<name>.md: {missing}"
