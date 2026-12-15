"""The TikZ renderer and the :class:`Diagram` a builder returns.

Scene -> TikZ source is pure Python and needs nothing installed. TikZ -> SVG
runs ``latex`` (DVI mode) and ``dvisvgm``, and only when an SVG is actually
asked for, so ``import vaft.diagram`` and building a diagram work on a machine
with no TeX at all. ``dvisvgm --no-fonts`` turns every glyph into a path, so
the SVG carries no font or image reference and renders the same on GitHub,
in Jupyter and on the documentation site.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path
from typing import List, Optional, Tuple, Union

from ._scene import Arrow, Image, Label, Marker, Polyline, Scene

_BODY_SLOT = "%%VAFT-BODY%%"
#: Everything between the TikZ source and the committed SVG that is not in the
#: source itself. It is folded into :attr:`Diagram.source_sha256`, so changing
#: the renderer marks every committed asset stale; bump it when the dvisvgm
#: flags or :func:`normalize_svg` change.
RENDER_RECIPE = "latex -> dvisvgm --no-fonts --bbox=papersize --optimize; normalize_svg v2"
_TOOLS = ("latex", "dvisvgm")
_MARKER_RADIUS = 0.06  # cm, filled O-point dot
_CROSS_HALF = 0.09  # cm, half arm of the X-point cross
_DOT_RADIUS = 0.016  # cm, a Poincare-section puncture


class DiagramToolchainError(RuntimeError):
    """The TeX tools a render needs are not on ``PATH``."""


def _num(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _xy(point) -> str:
    return f"({_num(point[0])},{_num(point[1])})"


#: TeX reads each source line into a 200000-byte buffer. Paths longer than this
#: are split across lines (TeX joins them); shorter ones keep their exact text,
#: so existing build records stay valid.
_TEX_LINE_LIMIT = 180_000


def _tikz_item(item) -> str:
    if isinstance(item, Polyline):
        points = [_xy(p) for p in item.points]
        path = " -- ".join(points)
        if len(path) > _TEX_LINE_LIMIT:
            path = " --\n".join(" -- ".join(points[i:i + 1000]) for i in range(0, len(points), 1000))
        if item.closed:
            path += " -- cycle"
        return f"\\draw[{item.style}] {path};"
    if isinstance(item, Marker):
        if item.kind == "o":
            return f"\\fill[{item.style}] {_xy(item.at)} circle[radius={_MARKER_RADIUS}];"
        if item.kind == ".":
            return f"\\fill[{item.style}] {_xy(item.at)} circle[radius={_DOT_RADIUS}];"
        d = _num(_CROSS_HALF)
        return (f"\\draw[{item.style}] {_xy(item.at)} +(-{d},-{d}) -- +({d},{d}) "
                f"+(-{d},{d}) -- +({d},-{d});")
    if isinstance(item, Arrow):
        style = item.style if not item.both else f"{item.style},<->"
        return f"\\draw[{style}] {_xy(item.start)} -- {_xy(item.end)};"
    if isinstance(item, Label):
        return f"\\node[{item.style},anchor={item.anchor}] at {_xy(item.at)} {{{item.text}}};"
    if isinstance(item, Image):
        # the hash makes the source -- and so the SVG's build record -- change when the picture does
        return (f"\\node[inner sep=0pt] at {_xy(item.at)} "
                f"{{\\vaftimage{{{_num(item.width)}cm}}{{{_num(item.height)}cm}}{{{item.name}}}}};"
                f" % image sha256={image_sha256(item.name)}")
    raise TypeError(f"not a scene item: {item!r}")


_IMAGE_REF = re.compile(r"\\vaftimage\{[^}]*\}\{[^}]*\}\{([A-Za-z0-9_.-]+)\}")
#: the template's dvisvgm image macro, and what pdflatex uses instead
_VAFTIMAGE_DVISVGM = ("\\newcommand{\\vaftimage}[3]{\\raisebox{0pt}[#2][0pt]{\\makebox[#1][l]"
                      "{\\raisebox{#2}{\\special{dvisvgm:img #1 #2 #3}}}}}")
_VAFTIMAGE_PDF = "\\newcommand{\\vaftimage}[3]{\\includegraphics[width=#1,height=#2]{#3}}"


def image_path(name: str) -> Path:
    """A packaged picture under ``vaft/diagram/images``."""
    path = Path(str(resources.files("vaft.diagram").joinpath("images", name)))
    if not path.is_file():
        raise FileNotFoundError(f"no packaged diagram image {name!r} under vaft/diagram/images")
    return path


def image_sha256(name: str) -> str:
    return hashlib.sha256(image_path(name).read_bytes()).hexdigest()


def _stage_images(document: str, cwd: Path) -> List[str]:
    """Copy every picture the document includes next to it; their names."""
    names = sorted(set(_IMAGE_REF.findall(document)))
    for name in names:
        shutil.copyfile(image_path(name), cwd / name)
    return names


def _embed_images(svg: str, names: List[str], cwd: Path) -> str:
    """Inline referenced pictures as data URIs: dvisvgm keeps them as external files."""
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
    for name in names:
        data = base64.b64encode((cwd / name).read_bytes()).decode("ascii")
        uri = f"data:{mime[Path(name).suffix.lower()]};base64,{data}"
        svg = re.sub(r"""((?:xlink:)?href=)(['"])""" + re.escape(name) + r"\2", lambda m: f"{m.group(1)}{m.group(2)}{uri}{m.group(2)}", svg)
        # a reference left behind points into a deleted temporary directory: fail rather than ship it
        if re.search(r"""href=['"]""" + re.escape(name), svg):
            raise RuntimeError(f"could not inline the picture {name!r}: dvisvgm wrote an unrecognised reference")
    return svg


def template() -> str:
    """The authored LaTeX template every scene is set into."""
    return resources.files("vaft.diagram").joinpath("templates/standalone.tex").read_text(encoding="utf-8")


def _tikz_lines(items):
    """One TikZ command per item, except that a run of ``"."`` markers in one style becomes few ``\\fill``.

    A Poincare section has thousands of punctures; drawn one path each they
    make a megabyte-sized SVG, as one path a fraction of that.
    """
    run_style, run = None, []
    for item in items:
        if isinstance(item, Marker) and item.kind == ".":
            # at most 200 per path: one path of thousands of circles exhausts TeX's main memory
            if (item.style != run_style or len(run) >= 200) and run:
                yield f"\\fill[{run_style}] " + " ".join(run) + ";"
                run = []
            run_style = item.style
            run.append(f"{_xy(item.at)} circle[radius={_DOT_RADIUS}]")
            continue
        if run:
            yield f"\\fill[{run_style}] " + " ".join(run) + ";"
            run_style, run = None, []
        yield _tikz_item(item)
    if run:
        yield f"\\fill[{run_style}] " + " ".join(run) + ";"


#: What :meth:`Diagram.save` writes, by suffix: what the file is, and the tools it needs on PATH.
#: The documentation lists these formats on every diagram (``vaft.diagram.docs_catalog``).
SAVE_FORMATS = {
    ".svg": ("rendered vector image, the canonical artifact", _TOOLS),
    ".tex": ("the complete TikZ document, the text source", ()),
    ".pdf": ("vector PDF", ("pdflatex",)),
}


def tikz_document(scene: Scene) -> str:
    """The complete, compilable LaTeX document for ``scene``."""
    body = "\n".join(_tikz_lines(scene.items))
    text = template()
    slot = f"\n{_BODY_SLOT}\n"
    if text.count(slot) != 1:
        raise RuntimeError(f"diagram template must hold exactly one {_BODY_SLOT} line")
    return text.replace(slot, f"\n{body}\n")


def _require_toolchain() -> dict:
    found = {tool: shutil.which(tool) for tool in _TOOLS}
    missing = [tool for tool, path in found.items() if path is None]
    if missing:
        raise DiagramToolchainError(
            "TikZ rendering requires the VAFT diagram build toolchain: "
            f"{', '.join(missing)} not found on PATH. Install a TeX distribution "
            "with TikZ and dvisvgm (TeX Live: texlive-latex-extra plus "
            "texlive-binaries; macOS: MacTeX), or use the committed SVGs under "
            "docs/assets/diagrams/. The TikZ source is available without it as "
            "Diagram.tikz."
        )
    return found


def _run(cmd, cwd: Path, what: str, env: Optional[dict] = None) -> None:
    # utf-8 with replacement, not the locale codec: a stray byte in a TeX message must not turn the report
    # into a UnicodeDecodeError
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=None if env is None else {**os.environ, **env})
    if proc.returncode != 0:
        log = cwd / "diagram.log"
        detail = log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.exists() else proc.stdout[-3000:]
        raise RuntimeError(f"{what} failed (exit {proc.returncode}):\n{detail}\n{proc.stderr[-2000:]}")


_GENERATOR_COMMENT = re.compile(r"<!--.*?-->\s*", re.S)
_DEFS = re.compile(r"<defs>(.*?)</defs>", re.S)
_DEF_ITEM = re.compile(r"<(path|use) ([^>]*?)/>")
_ATTR = re.compile(r"([\w:-]+)='([^']*)'")
_GLYPH_REF = re.compile(r"href='#([^']+)'")


def _canonical_glyphs(text: str) -> str:
    """Name and order glyph definitions by their content, not by font number.

    dvisvgm numbers fonts (``g7-40``, ``g10-90``) in an order that changes
    between runs of the same DVI, so the same picture comes out with its
    ``<defs>`` permuted and renamed. A definition is either an outline
    (``<path d=...>``) or a scaled reuse of another (``<use href transform>``);
    each is keyed by what it draws, identical ones are merged, and they are
    renamed ``g0, g1, ...`` in key order with every reference re-pointed. The
    drawing is unchanged.
    """
    match = _DEFS.search(text)
    if match is None:
        return text
    inner = match.group(1)
    if _DEF_ITEM.sub("", inner).strip():
        return text  # something other than glyph definitions; leave it alone
    items = {}
    for tag, attrs in _DEF_ITEM.findall(inner):
        attr = dict(_ATTR.findall(attrs))
        items[attr.pop("id")] = (tag, attr)

    keys = {}

    def key(ident):
        if ident not in keys:
            tag, attr = items[ident]
            if tag == "path":
                keys[ident] = ("0", attr.get("d", ""))
            else:
                target = attr.get("xlink:href", attr.get("href", ""))[1:]
                keys[ident] = ("1", key(target) if target in items else target, attr.get("transform", ""))
        return keys[ident]

    for ident in items:
        key(ident)
    ordered = sorted(set(keys.values()), key=repr)
    new_id = {k: f"g{i}" for i, k in enumerate(ordered)}
    rename = {ident: new_id[k] for ident, k in keys.items()}
    first = {}
    for ident, k in keys.items():
        first.setdefault(k, ident)

    lines = []
    for k in ordered:
        tag, attr = items[first[k]]
        if tag == "path":
            lines.append(f"<path id='{new_id[k]}' d='{attr.get('d', '')}'/>")
        else:
            href_name = "xlink:href" if "xlink:href" in attr else "href"
            target = attr.get(href_name, "")[1:]
            extra = "".join(f" {name}='{value}'" for name, value in sorted(attr.items()) if name != href_name)
            lines.append(f"<use id='{new_id[k]}' {href_name}='#{rename.get(target, target)}'{extra}/>")
    defs = "<defs>\n" + "\n".join(lines) + "\n</defs>"
    head, tail = text[:match.start()], text[match.end():]
    tail = _GLYPH_REF.sub(lambda m: f"href='#{rename.get(m.group(1), m.group(1))}'", tail)
    return head + defs + tail


def normalize_svg(text: str) -> str:
    """Strip what differs between runs and machines but not in the picture.

    Removes the generator comment (it names the dvisvgm version) and makes
    glyph naming independent of dvisvgm's run-to-run font numbering. The
    render tests pin the result by rendering twice.
    """
    text = _GENERATOR_COMMENT.sub("", text)
    text = _canonical_glyphs(text)
    return text.rstrip() + "\n"


def render_svg(document: str) -> str:
    """Compile a LaTeX document to a self-contained SVG string."""
    tools = _require_toolchain()
    with tempfile.TemporaryDirectory(prefix="vaft-diagram-") as tmp:
        cwd = Path(tmp)
        (cwd / "diagram.tex").write_text(document, encoding="utf-8")
        images = _stage_images(document, cwd)
        _run([tools["latex"], "-interaction=nonstopmode", "-halt-on-error", "diagram.tex"], cwd, "latex")
        # papersize: the box TikZ and standalone computed. --exact-bbox and
        # --bbox=min over-extend the 3-D view by ~90 pt of empty margin.
        _run([tools["dvisvgm"], "--no-fonts", "--bbox=papersize", "--optimize",
              "--output=diagram.svg", "diagram.dvi"], cwd, "dvisvgm")
        return normalize_svg(_embed_images((cwd / "diagram.svg").read_text(encoding="utf-8"), images, cwd))


def render_pdf(document: str, target: Path) -> None:
    """Compile a LaTeX document to PDF at ``target`` (an optional export)."""
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise DiagramToolchainError("PDF export requires pdflatex on PATH.")
    with tempfile.TemporaryDirectory(prefix="vaft-diagram-") as tmp:
        cwd = Path(tmp)
        # pdflatex cannot use the dvisvgm driver line; drop it for this export.
        (cwd / "diagram.tex").write_text(document.replace("\\def\\pgfsysdriver{pgfsys-dvisvgm.def}\n", "")
                                         .replace(_VAFTIMAGE_DVISVGM, _VAFTIMAGE_PDF), encoding="utf-8")
        _stage_images(document, cwd)
        # a fixed epoch stamps the creation date and the trailer /ID, so one source gives one PDF (#2253)
        _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "diagram.tex"], cwd, "pdflatex",
             env={"SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"})
        shutil.copyfile(cwd / "diagram.pdf", target)


def committed_assets_dir() -> Path:
    """``docs/assets/diagrams`` of the source checkout this module runs from."""
    return Path(__file__).resolve().parents[2] / "docs" / "assets" / "diagrams"


#: The first comment of a committed SVG: how it was built, so freshness needs no shared
#: manifest, which conflicted on every concurrent diagram change.
RECORD_PREFIX = "<!-- vaft.diagram "
RECORD_SUFFIX = " -->"


def svg_record_line(call: str, source_sha256: str, svg_sha256: str) -> str:
    """The record line :func:`with_svg_record` writes: JSON inside an XML comment.

    ``--`` may not appear inside an XML comment, so it is written as ``-\\u002d``,
    which :func:`json.loads` reads back unchanged.
    """
    payload = json.dumps({"call": call, "source_sha256": source_sha256, "svg_sha256": svg_sha256},
                         sort_keys=True).replace("--", "-\\u002d")
    return f"{RECORD_PREFIX}{payload}{RECORD_SUFFIX}"


def split_svg_record(text: str) -> Tuple[Optional[dict], str]:
    """``(record, body)``: the build record of a committed SVG (``None`` if it has none) and the SVG without it.

    The record is the line right after the XML declaration (or the first line
    when there is none); ``body`` is the file exactly as the renderer wrote it,
    which is what ``svg_sha256`` hashes.
    """
    lines = text.split("\n")
    index = 1 if lines and lines[0].startswith("<?xml") else 0
    if len(lines) > index and lines[index].startswith(RECORD_PREFIX) and lines[index].endswith(RECORD_SUFFIX):
        try:
            record = json.loads(lines[index][len(RECORD_PREFIX):-len(RECORD_SUFFIX)])
        except ValueError:
            return None, text
        return record, "\n".join(lines[:index] + lines[index + 1:])
    return None, text


def with_svg_record(body: str, call: str, source_sha256: str) -> str:
    """``body`` (rendered SVG text) with its build record inserted after the XML declaration."""
    record = svg_record_line(call, source_sha256, hashlib.sha256(body.encode("utf-8")).hexdigest())
    lines = body.split("\n")
    index = 1 if lines and lines[0].startswith("<?xml") else 0
    return "\n".join(lines[:index] + [record] + lines[index:])


def committed_svg(source_sha256: str) -> Optional[str]:
    """The committed SVG rendered from exactly this TikZ source, if there is one.

    Each committed SVG carries its own build record (:func:`split_svg_record`).
    An installed package has no ``docs/`` beside it, and an asset whose
    recorded source hash differs was drawn from different source; both return
    ``None``. The returned text is the SVG as rendered, without the record.
    """
    directory = committed_assets_dir()
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("*.svg")):
        try:
            record, body = split_svg_record(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if record is None or record.get("source_sha256") != source_sha256:
            continue
        # The source hash says which picture the asset should be; the SVG hash
        # (over the body, as the renderer wrote it) says the file still is that
        # picture, not a stale or hand-edited one.
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != record.get("svg_sha256"):
            return None
        return body
    return None


class Diagram:
    """A built scientific diagram: TikZ source now, SVG on first request.

    Displays itself inline in Jupyter through ``_repr_svg_``.
    """

    def __init__(self, name: str, scene: Scene, *, model=None):
        self.name = name
        self.scene = scene
        #: The physical model every projection of this diagram was built from.
        self.model = model
        self._svg: Optional[str] = None

    @property
    def tikz(self) -> str:
        """The complete LaTeX/TikZ document. Needs no TeX installation."""
        return tikz_document(self.scene)

    @property
    def source_sha256(self) -> str:
        """Hash of :attr:`tikz` and :data:`RENDER_RECIPE`: what the committed-asset check compares."""
        return hashlib.sha256(f"{RENDER_RECIPE}\n{self.tikz}".encode("utf-8")).hexdigest()

    @property
    def svg(self) -> str:
        """The rendered, normalised SVG text. Renders on first access.

        Without the TeX toolchain, a diagram whose TikZ source matches a
        committed asset is served from ``docs/assets/diagrams/``: each asset's build
        record holds the source hash it was rendered from, so the file is
        the picture this call would have drawn, not a nearby one. Anything
        else still raises :class:`DiagramToolchainError`.
        """
        if self._svg is None:
            try:
                self._svg = render_svg(self.tikz)
            except DiagramToolchainError:
                committed = committed_svg(self.source_sha256)
                if committed is None:
                    raise
                self._svg = committed
        return self._svg

    def _repr_svg_(self) -> str:
        return self.svg

    def save(self, path: Union[str, Path]) -> Path:
        """Write the diagram in one of :data:`SAVE_FORMATS`: ``.svg`` (canonical), ``.tex`` or ``.pdf``."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in SAVE_FORMATS:
            raise ValueError(f"cannot save a diagram as {suffix or 'a file with no suffix'!r}; "
                             f"use {', '.join(list(SAVE_FORMATS)[:-1])} or {list(SAVE_FORMATS)[-1]}")
        if suffix == ".svg":
            path.write_text(self.svg, encoding="utf-8", newline="\n")
        elif suffix == ".tex":
            path.write_text(self.tikz, encoding="utf-8", newline="\n")
        elif suffix == ".pdf":
            render_pdf(self.tikz, path)
        else:  # a suffix added to SAVE_FORMATS without a writer here
            raise NotImplementedError(f"Diagram.save has no writer for {suffix!r}")
        return path

    def __repr__(self) -> str:
        return f"<vaft.diagram.Diagram {self.name!r}: {len(self.scene.items)} items>"


_SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.S)
_SVG_ID = re.compile(r"""\bid=(['"])([^'"]+)\1""")
_SVG_REFERENCE = re.compile(r"""(['"(])#([^'")\s]+)""")


class DiagramRow:
    """Several diagrams side by side in one SVG, for a notebook cell.

    Each panel keeps its own drawing and scale; only its element ids are
    prefixed, because the glyph and clip ids of separately rendered SVGs
    collide once they share a document.  Displays itself inline in Jupyter
    through ``_repr_svg_``; ``svg`` is the combined text.
    """

    def __init__(self, diagrams, *, gap_pt: float = 18.0):
        self.diagrams = tuple(diagrams)
        if not self.diagrams:
            raise ValueError("side_by_side needs at least one diagram")
        self.gap_pt = float(gap_pt)
        self.name = "+".join(getattr(d, "name", "diagram") for d in self.diagrams)
        self._svg: Optional[str] = None

    @property
    def svg(self) -> str:
        if self._svg is None:
            panels, x, height = [], 0.0, 0.0
            for index, diagram in enumerate(self.diagrams):
                text = diagram.svg
                opening = _SVG_OPEN.search(text)
                if opening is None:
                    raise ValueError(f"{getattr(diagram, 'name', 'diagram')} produced no <svg> element")
                attributes = dict(re.findall(r"""([\w:]+)=['"]([^'"]*)['"]""", opening.group(0)))
                width = float(re.sub(r"[a-z]+$", "", attributes["width"]))
                panel_height = float(re.sub(r"[a-z]+$", "", attributes["height"]))
                view_box = attributes.get("viewBox", f"0 0 {width} {panel_height}")
                body = text[opening.end():text.rindex("</svg>")]
                prefix = f"p{index}-"
                ids = {match[1] for match in _SVG_ID.findall(body)}
                body = _SVG_ID.sub(lambda m: f"id={m.group(1)}{prefix}{m.group(2)}{m.group(1)}", body)
                body = _SVG_REFERENCE.sub(
                    lambda m: f"{m.group(1)}#{prefix}{m.group(2)}" if m.group(2) in ids else m.group(0), body)
                panels.append(f"<svg x='{x:.3f}' y='0' width='{width:.3f}' height='{panel_height:.3f}' "
                              f"viewBox='{view_box}'>{body}</svg>")
                x += width + self.gap_pt
                height = max(height, panel_height)
            total = x - self.gap_pt
            self._svg = (
                "<svg version='1.1' xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' "
                f"width='{total:.3f}pt' height='{height:.3f}pt' viewBox='0 0 {total:.3f} {height:.3f}'>"
                + "".join(panels) + "</svg>"
            )
        return self._svg

    def _repr_svg_(self) -> str:
        return self.svg


def side_by_side(*diagrams, gap_pt: float = 18.0) -> DiagramRow:
    """Lay rendered diagrams out in one row: ``side_by_side(a, b, c)`` shows them as one figure."""
    return DiagramRow(diagrams, gap_pt=gap_pt)


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = (
    "Diagram", "DiagramRow", "DiagramToolchainError",
)
