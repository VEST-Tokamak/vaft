"""SVG rendering, notebook display and freshness of the committed assets."""

import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import vaft.diagram
from vaft.diagram import _render, build

HAS_TEX = all(shutil.which(tool) for tool in ("latex", "dvisvgm"))
needs_tex = pytest.mark.skipif(not HAS_TEX, reason="latex and dvisvgm are not installed")
ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "diagrams"


def _modules_after(statement):
    code = f"import sys; {statement}; print(' '.join(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(out.stdout.split())


def test_importing_the_namespace_loads_no_renderer_or_plotting_stack():
    loaded = _modules_after("import vaft, vaft.diagram")
    assert "matplotlib" not in loaded
    assert not {"vaft.diagram._render", "vaft.diagram._magnetic_island", "vaft.formula.catalog"} & loaded


def test_vaft_exposes_diagram_lazily():
    import vaft

    assert "diagram" in vaft.__all__
    assert "vaft.diagram" not in _modules_after("import vaft")


def test_the_tikz_source_needs_no_tex(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    d = vaft.diagram.magnetic_island()
    assert d.tikz.startswith("% VAFT diagram template")
    assert "\\begin{tikzpicture}" in d.tikz and "%%VAFT-BODY%%" not in d.tikz


def test_rendering_without_the_toolchain_says_what_is_missing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(vaft.diagram.DiagramToolchainError, match="VAFT diagram build toolchain"):
        vaft.diagram.magnetic_island().svg


def test_without_the_toolchain_a_canonical_diagram_is_served_from_its_committed_asset(monkeypatch):
    """The tutorials run offline with no TeX: a diagram built with the exact
    arguments of a committed asset displays that asset, byte for byte as the
    renderer wrote it (its build record line is not part of the picture)."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    d = vaft.diagram.rational_surface()
    _, body = build.read_record(ASSETS / "rational_surface.svg")
    assert d.svg == body


def test_without_the_toolchain_a_non_canonical_diagram_still_refuses(monkeypatch):
    """A nearby picture is not the same picture: other arguments, other source."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(vaft.diagram.DiagramToolchainError):
        vaft.diagram.rational_surface(m=3, n=2).svg


def test_without_the_toolchain_an_edited_committed_asset_is_not_served(monkeypatch, tmp_path):
    """The record's SVG hash guards the file itself: a hand-edited body under a
    correct build record is refused, not displayed."""
    record, _ = build.read_record(ASSETS / "rational_surface.svg")
    edited = _render.svg_record_line(record["call"], record["source_sha256"], record["svg_sha256"])
    (tmp_path / "rational_surface.svg").write_text(f"<?xml version='1.0'?>\n{edited}\n<svg>edited</svg>\n",
                                                   encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(_render, "committed_assets_dir", lambda: tmp_path)
    with pytest.raises(vaft.diagram.DiagramToolchainError):
        vaft.diagram.rational_surface().svg


def test_without_a_source_checkout_there_is_no_committed_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(_render, "committed_assets_dir", lambda: tmp_path)
    with pytest.raises(vaft.diagram.DiagramToolchainError):
        vaft.diagram.rational_surface().svg


def test_save_refuses_an_unknown_format(tmp_path):
    with pytest.raises(ValueError, match=".svg"):
        vaft.diagram.magnetic_island().save(tmp_path / "island.png")


def test_the_template_ships_with_the_package():
    text = _render.template()
    assert text.count("\n%%VAFT-BODY%%\n") == 1


def test_no_template_style_is_defined_twice():
    # a second definition silently replaces the first: a new family's "region"
    # once shrank every stability chart's region labels
    names = re.findall(r"^\s*([\w ]+)/\.style=", _render.template(), re.M)
    assert sorted({n for n in names if names.count(n) > 1}) == []


def test_the_committed_reference_diagrams_are_fresh():
    assert build.check(ASSETS) == []


#: Three small, valid calls that stand in for the full asset tree in the tests that mutate or
#: migrate assets. Their mode numbers differ, so each has its own TikZ source and source hash.
COMPACT_CALLS = (
    ("surface_2_1.svg", "rational_surface", {"m": 2, "n": 1}),
    ("surface_3_2.svg", "rational_surface", {"m": 3, "n": 2}),
    ("surface_4_3.svg", "rational_surface", {"m": 4, "n": 3}),
)
HAND_EDITED = "the SVG does not match its build record (edited by hand?)"
STALE = "stale -- its TikZ source or the render recipe changed; run python -m vaft.diagram.build"


@pytest.fixture
def compact_assets(tmp_path, monkeypatch):
    """A temporary asset directory with three recorded SVGs, and a CANONICAL that names only them.

    Each file is laid out as the build writes it: a small SVG body shaped like the renderer's
    output, under the record line from with_svg_record carrying the call text and the real
    source hash of its diagram. The full committed tree is covered by the freshness and
    per-record tests; this keeps the mutation tests from copying every asset.
    """
    canonical = {}
    sources = set()
    for name, builder, kwargs in COMPACT_CALLS:
        m, n = kwargs["m"], kwargs["n"]
        body = (
            "<?xml version='1.0' encoding='UTF-8'?>\n"
            "<svg version='1.1' xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink'"
            " width='120pt' height='90pt' viewBox='0 0 120 90'>\n"
            "<g id='page1'>\n"
            f"<path d='M10 80Q60 {80 - 10 * m} 110 {80 - 20 * n}' fill='none' stroke='#000'/>\n"
            f"<circle cx='{20 * m}' cy='{80 - 20 * n}' r='1.7'/>\n"
            "</g>\n"
            "</svg>\n"
        )
        source = build._diagram(builder, kwargs).source_sha256
        sources.add(source)
        text = _render.with_svg_record(body, build._call_text(builder, kwargs), source)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
        canonical[name] = (builder, dict(kwargs))
    assert len(sources) == len(COMPACT_CALLS)
    monkeypatch.setattr(build, "CANONICAL", canonical)
    return tmp_path


def test_check_catches_a_hand_edited_or_orphaned_asset(compact_assets):
    assert build.check(compact_assets) == []
    target = compact_assets / "surface_3_2.svg"
    target.write_text(target.read_text(encoding="utf-8").replace("</svg>", "<!-- edited --></svg>"),
                      encoding="utf-8")
    (compact_assets / "stray.svg").write_text("<svg/>", encoding="utf-8")
    assert build.check(compact_assets) == [
        f"surface_3_2.svg: {HAND_EDITED}",
        "stray.svg: orphaned asset, not produced by the build",
    ]


@needs_tex
@pytest.mark.parametrize("projection", ["poloidal", "top", "3d"])
def test_rendered_svg_is_valid_and_self_contained(projection):
    d = vaft.diagram.magnetic_island(projection=projection)
    svg = d._repr_svg_()
    root = ET.fromstring(svg.encode())
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    hrefs = re.findall(r"href=['\"]([^'\"]*)['\"]", svg)
    assert all(h.startswith("#") for h in hrefs), "external reference in the SVG"
    assert "<image" not in svg and "<!--" not in svg
    for marker in ("/tmp", "/private/", "/Users/", "/home/", "vaft-diagram-", "dvisvgm"):
        assert marker not in svg


@needs_tex
def test_rendering_is_deterministic_and_saves(tmp_path):
    first = vaft.diagram.magnetic_island(projection="top").save(tmp_path / "a.svg").read_text()
    second = vaft.diagram.magnetic_island(projection="top").svg
    assert first == second


def test_check_catches_a_stale_or_missing_asset(compact_assets, monkeypatch):
    assert build.check(compact_assets) == []
    (compact_assets / "surface_3_2.svg").unlink()
    assert build.check(compact_assets) == ["surface_3_2.svg: missing"]
    # a change to the render recipe makes every remaining asset stale
    monkeypatch.setattr(_render, "RENDER_RECIPE", _render.RENDER_RECIPE + " changed")
    assert build.check(compact_assets) == [
        f"surface_2_1.svg: {STALE}",
        "surface_3_2.svg: missing",
        f"surface_4_3.svg: {STALE}",
    ]


def test_the_committed_assets_are_checked_out_with_lf_everywhere():
    out = subprocess.run(
        ["git", "check-attr", "eol", "--", "docs/assets/diagrams/x_point.svg",
         "docs/assets/diagrams/magnetic_island_poloidal.svg"],
        cwd=ASSETS.parents[2], capture_output=True, text=True,
    )
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    assert out.stdout.count("eol: lf") == 2, out.stdout


def test_check_reports_a_raising_builder_and_goes_on(compact_assets, monkeypatch):
    """One builder raising aborted the whole freshness report with a traceback; it is now one problem
    line and the assets after it are still checked, so a later hand edit is reported too."""
    assert build.check(compact_assets) == []
    with pytest.raises(ValueError) as raised:
        vaft.diagram.magnetic_island(projection="nope")
    monkeypatch.setitem(build.CANONICAL, "surface_2_1.svg", ("magnetic_island", {"projection": "nope"}))
    assert next(iter(build.CANONICAL)) == "surface_2_1.svg"  # the broken builder is checked first
    target = compact_assets / "surface_4_3.svg"
    target.write_text(target.read_text(encoding="utf-8").replace("</svg>", "<!-- edited --></svg>"),
                      encoding="utf-8")
    assert build.check(compact_assets) == [
        f"surface_2_1.svg: builder raised ValueError: {raised.value}",
        f"surface_4_3.svg: {HAND_EDITED}",
    ]


def test_the_tex_pipe_is_decoded_as_utf8_with_replacement(monkeypatch, tmp_path):
    """``text=True`` alone decodes with the locale codec and strict errors, so a stray byte in a TeX message
    raised UnicodeDecodeError instead of the render's own report. Cold review 0.8.0 diagram-A F5."""
    seen = {}

    class _Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return _Done()

    monkeypatch.setattr(_render.subprocess, "run", fake_run)
    _render._run(["latex"], tmp_path, "latex")
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace" and seen["text"] is True


def test_every_committed_svg_carries_its_own_build_record():
    """Freshness lives in each SVG, so diagram PRs share no generated manifest."""
    assert not (ASSETS / build.LEGACY_MANIFEST).exists()
    for name, (builder, kwargs) in build.CANONICAL.items():
        record, body = build.read_record(ASSETS / name)
        assert record is not None, name
        assert record["call"] == build._call_text(builder, kwargs)
        assert record["svg_sha256"] == build._sha256(body.encode("utf-8")), name


def test_the_record_round_trips_and_survives_a_double_hyphen():
    body = "<?xml version='1.0' encoding='UTF-8'?>\n<svg>x</svg>\n"
    text = _render.with_svg_record(body, "vaft.diagram.f(label='a--b')", "s" * 64)
    assert "--b" not in text.split("\n")[1][len(_render.RECORD_PREFIX):-len(_render.RECORD_SUFFIX)]
    record, back = _render.split_svg_record(text)
    assert back == body and record["call"] == "vaft.diagram.f(label='a--b')" and record["source_sha256"] == "s" * 64


def test_check_refuses_an_unrecorded_svg_and_a_resurrected_manifest(compact_assets):
    assert build.check(compact_assets) == []
    name = "surface_3_2.svg"
    _, body = build.read_record(compact_assets / name)
    # a stale branch's file from before per-SVG records
    (compact_assets / name).write_text(body, encoding="utf-8", newline="\n")
    (compact_assets / build.LEGACY_MANIFEST).write_text("{}\n", encoding="utf-8")
    problems = build.check(compact_assets)
    assert len(problems) == 2, problems
    assert problems[0] == f"{name}: no build record; run python -m vaft.diagram.build"
    assert problems[1].startswith(f"{build.LEGACY_MANIFEST}: obsolete")
    assert problems[1].endswith("git rm it and run python -m vaft.diagram.build")


def test_build_migrates_a_legacy_manifest_without_re_rendering(compact_assets, monkeypatch):
    assert build.check(compact_assets) == []
    recorded = {name: (compact_assets / name).read_text(encoding="utf-8") for name in build.CANONICAL}
    legacy = {}
    for name in build.CANONICAL:
        record, body = build.read_record(compact_assets / name)
        (compact_assets / name).write_text(body, encoding="utf-8", newline="\n")
        assert build.read_record(compact_assets / name)[0] is None
        legacy[name] = {"source_sha256": record["source_sha256"], "svg_sha256": record["svg_sha256"]}
    (compact_assets / build.LEGACY_MANIFEST).write_text(json.dumps({"diagrams": legacy}), encoding="utf-8")
    monkeypatch.setattr(_render, "render_svg", lambda tikz: pytest.fail("a fresh asset was re-rendered"))
    assert build.build(compact_assets) == []
    assert not (compact_assets / build.LEGACY_MANIFEST).exists()
    # each body is kept byte for byte and gets back the record it had before the migration
    assert {name: (compact_assets / name).read_text(encoding="utf-8") for name in build.CANONICAL} == recorded
    assert build.check(compact_assets) == []


def test_a_path_longer_than_the_tex_line_buffer_is_split_and_a_short_one_is_not():
    """A resolved tokamak trail is ~20000 points, one \\draw line past TeX's
    200000-byte buffer ("Unable to read an entire line"). Short paths must keep
    their exact text, or every committed build record would go stale."""
    from vaft.diagram._render import _TEX_LINE_LIMIT, _tikz_item
    from vaft.diagram._scene import Polyline

    points = [(i / 19999, 0.5) for i in range(20000)]
    long = _tikz_item(Polyline.of(points, "orbit ion"))
    assert len(long) > _TEX_LINE_LIMIT and max(len(line) for line in long.splitlines()) < 200_000
    # Only line breaks are inserted: the path is the same TikZ path.
    one_line = r"\draw[orbit ion] " + " -- ".join(_render._xy(p) for p in points) + ";"
    assert long.replace(" --\n", " -- ") == one_line
    short = _tikz_item(Polyline.of([(0, 0), (1, 1)], "orbit ion"))
    assert short == r"\draw[orbit ion] (0,0) -- (1,1);"
