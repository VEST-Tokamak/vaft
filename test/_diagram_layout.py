"""Shared layout QA for ``vaft.diagram`` tests: boxes, arrows and labels checked geometrically.

Concept-style diagrams draw each node as a closed :class:`~vaft.diagram._scene.Polyline`
outline plus a :class:`~vaft.diagram._scene.Label`, both tagged ``role="node:<name>"``,
and each connection as one :class:`~vaft.diagram._scene.Arrow` or open ``Polyline``
tagged ``role="edge:<a>-><b>"``. The owner's layout rules for these diagrams are:

* boxes do not overlap (:func:`overlaps`);
* an arrow starts and ends at the outlines of the boxes it joins (:func:`reaches`) and
  crosses no foreign box (:func:`crossings`, an exact segment--rectangle test,
  Liang--Barsky clipping, not sampling);
* a bent arrow is ONE polyline with ONE head -- a polyline plus a separate arrow leaves a
  stray head (:func:`split_arrows`);
* a label fits its box as LaTeX sets it, with no overfull line (:func:`label_fit`).

Each check returns a list of :class:`Problem`; :func:`assert_clean` fails a test on any.
Tests import it as ``from _diagram_layout import ...`` (``test/`` is on ``sys.path``
through ``conftest.py``). This module is test-only and touches no package code.
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pytest

from vaft.diagram import _render
from vaft.diagram._concept import _PAD
from vaft.diagram._scene import Arrow, Label, Polyline

#: geometric tolerance [cm]: touching (a shared edge, an arrow tip on an outline) is not a defect
EPS = 1e-6
#: TeX points per centimetre
_PT_PER_CM = 72.27 / 2.54

#: the same gate as ``needs_tex`` in ``test_diagram_render.py``; measuring needs only ``latex``
HAS_TEX = all(shutil.which(tool) for tool in ("latex", "dvisvgm"))


@dataclass(frozen=True)
class Rect:
    """An axis-aligned box in scene centimetres."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float

    def shifted(self, dx: float = 0.0, dy: float = 0.0) -> Rect:
        return Rect(self.name, self.x0 + dx, self.x1 + dx, self.y0 + dy, self.y1 + dy)


@dataclass(frozen=True)
class Problem:
    """One layout defect: ``kind`` names the check, ``what`` the parts involved."""

    kind: str
    what: tuple[str, ...]
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.kind}: {' / '.join(self.what)}" + (f" ({self.detail})" if self.detail else "")


def _scene(d):
    """A :class:`Diagram`'s scene, or the scene itself."""
    return getattr(d, "scene", d)


# ---------------------------------------------------------------- extraction


def boxes(d, prefix: str = "node:") -> dict[str, Rect]:
    """Each node's outline bounding box, keyed by the role with ``prefix`` stripped.

    A node's outline is its closed polylines (a database drum's body); a role with no
    closed polyline falls back to all its polylines. Roles without polylines are skipped.
    """
    points: dict[str, list] = {}
    closed: dict[str, bool] = {}
    for item in _scene(d).items:
        role = item.role or ""
        if not role.startswith(prefix) or not isinstance(item, Polyline):
            continue
        name = role[len(prefix):]
        if item.closed and not closed.get(name):
            points[name], closed[name] = [], True  # closed outlines replace any open fallback
        if item.closed or not closed.get(name):
            points.setdefault(name, []).extend(item.points)
    out = {}
    for name, pts in points.items():
        xs, ys = zip(*pts)
        out[name] = Rect(name, min(xs), max(xs), min(ys), max(ys))
    return out


def edges(d, prefix: str = "edge:") -> dict[str, list]:
    """The drawn line pieces (``Arrow`` and open ``Polyline``) of each role starting with ``prefix``.

    Labels sharing an edge role are not lines and are left out; a role that holds only
    labels is absent.
    """
    out: dict[str, list] = {}
    for item in _scene(d).items:
        role = item.role or ""
        if role.startswith(prefix) and (isinstance(item, Arrow) or (isinstance(item, Polyline) and not item.closed)):
            out.setdefault(role, []).append(item)
    return out


def ends(role: str) -> tuple[str, ...]:
    """The node names a line role joins: ``"edge:a->b"`` -> ``("a", "b")``, ``"bus:a"`` -> ``("a",)``."""
    body = role.split(":", 1)[1] if ":" in role else role
    return tuple(part for part in body.split("->") if part)


# ---------------------------------------------------------------- arrow heads


def _split_options(text: str) -> list[str]:
    """Top-level comma-separated TikZ options of ``text``."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return [o for o in out if o]


_STYLE_DEF = re.compile(r"^\s*([A-Za-z][\w !-]*?)/\.style=\{(.*)\},?\s*(?:%.*)?$", re.MULTILINE)
_BRACED = re.compile(r"\{[^{}]*\}|\[[^\]]*\]")


def _tip_spec(option: str):
    """``True``/``False`` if ``option`` sets the line's tips (``->``, ``-``, ``-{Latex[...]}``, ``arrows=<-``), else None.

    In TikZ an option with a top-level ``-`` and no ``key=`` is an arrow specification
    -- ``-latex``, ``|-Circle`` and ``-`` (no tips) included -- so any tip name counts.
    """
    option = option.strip()
    if option.startswith(("arrows=", "arrows =")):
        option = option.split("=", 1)[1].strip().strip("{}")
    bare = _BRACED.sub("", option)  # ``-{Latex[length=2mm]}`` is a tip spec despite its ``=``
    if "=" in bare or bare.count("-") != 1:
        return None
    start, end = bare.split("-")
    return bool(start.strip() or end.strip() or option != "-")


@lru_cache(maxsize=1)
def _template_styles() -> dict[str, tuple[str, ...]]:
    text = _render.template()
    styles = {m.group(1).strip(): tuple(_split_options(m.group(2))) for m in _STYLE_DEF.finditer(text)}
    declared = len(re.findall(r"/\.(?:style|append style|style n args)\b", text))
    if declared != len(styles):  # a multi-line or ``.append style`` definition this reader cannot follow
        raise RuntimeError(f"read {len(styles)} of the template's {declared} style definitions: update _STYLE_DEF")
    return styles


def _resolve_tips(options: Iterable[str], styles: Mapping[str, tuple[str, ...]], seen: frozenset = frozenset()):
    """The tips ``options`` leave a line with, read in order as TikZ does: the last setting wins; None if unset."""
    state = None
    for option in options:
        tip = _tip_spec(option)
        if tip is not None:
            state = tip
        elif option in styles and option not in seen:
            inner = _resolve_tips(styles[option], styles, seen | {option})
            if inner is not None:
                state = inner
    return state


@lru_cache(maxsize=1)
def head_styles() -> frozenset:
    """Every style in ``templates/standalone.tex`` that draws an arrow head (directly or inherited)."""
    styles = _template_styles()
    return frozenset(name for name in styles if _resolve_tips(styles[name], styles))


def is_headed(item) -> bool:
    """Whether ``item`` renders with an arrow head: its style resolves to one, or a two-headed ``Arrow``."""
    if isinstance(item, Arrow) and item.both:
        return True
    if not isinstance(item, (Arrow, Polyline)):
        return False
    return bool(_resolve_tips(_split_options(item.style), _template_styles()))


# ---------------------------------------------------------------- geometry checks


def _pairs(allow) -> set:
    return {frozenset(pair) if not isinstance(pair, frozenset) else pair for pair in allow}


def overlaps(bx: Mapping[str, Rect], *, allow: Iterable = (), eps: float = EPS) -> list[Problem]:
    """Every pair of boxes sharing area; boxes that only touch do not count."""
    allowed = _pairs(allow)
    names = sorted(bx)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if frozenset((a, b)) in allowed:
                continue
            ra, rb = bx[a], bx[b]
            dx = min(ra.x1, rb.x1) - max(ra.x0, rb.x0)
            dy = min(ra.y1, rb.y1) - max(ra.y0, rb.y0)
            if dx > eps and dy > eps:
                out.append(Problem("overlap", (a, b), f"{dx:.3f} x {dy:.3f} cm"))
    return out


def segment_enters(p0, p1, rect: Rect, eps: float = EPS):
    """Liang--Barsky: the parameter interval ``(t0, t1)`` of segment ``p0 -> p1`` strictly inside ``rect``, or None.

    The rectangle is shrunk by ``eps`` so a segment along an edge or ending on the
    outline does not count.
    """
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - (rect.x0 + eps)), (dx, (rect.x1 - eps) - x0),
                 (-dy, y0 - (rect.y0 + eps)), (dy, (rect.y1 - eps) - y0)):
        if p == 0.0:
            if q < 0.0:
                return None  # parallel to this edge and outside it
            continue
        r = q / p
        if p < 0.0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return (t0, t1)


def _segments(item):
    if isinstance(item, Arrow):
        yield item.start, item.end
        return
    pts = list(item.points)
    if item.closed:
        pts.append(pts[0])
    yield from itertools.pairwise(pts)


def crossings(bx: Mapping[str, Rect], ed: Mapping[str, list], *, ends: Callable[[str], Sequence[str]] = ends,
              allow: Iterable = (), eps: float = EPS) -> list[Problem]:
    """Every line piece that passes through a box it does not join.

    ``allow`` holds ``(role, box_name)`` pairs to tolerate -- each needs a comment
    at the call site saying why.
    """
    allowed = {tuple(a) for a in allow}
    out = []
    for role in sorted(ed):
        joined = set(ends(role))
        for item in ed[role]:
            for p0, p1 in _segments(item):
                for name, rect in bx.items():
                    if name in joined or (role, name) in allowed:
                        continue
                    hit = segment_enters(p0, p1, rect, eps)
                    if hit is not None:
                        out.append(Problem("crossing", (role, name),
                                           f"segment {tuple(round(v, 3) for v in p0)} -> "
                                           f"{tuple(round(v, 3) for v in p1)}"))
    return sorted(set(out), key=lambda p: p.what)


def _signed_distance(point, rect: Rect) -> float:
    """Distance from ``point`` to ``rect``'s outline: positive outside, negative inside."""
    x, y = point
    dx = max(rect.x0 - x, 0.0, x - rect.x1)
    dy = max(rect.y0 - y, 0.0, y - rect.y1)
    if dx or dy:
        return float((dx * dx + dy * dy) ** 0.5)
    return -min(x - rect.x0, rect.x1 - x, y - rect.y0, rect.y1 - y)


def _tail_and_tip(pieces):
    first, last = pieces[0], pieces[-1]
    tail = first.start if isinstance(first, Arrow) else first.points[0]
    tip = last.end if isinstance(last, Arrow) else last.points[-1]
    return tail, tip


def reaches(bx: Mapping[str, Rect], ed: Mapping[str, list], *, ends: Callable[[str], Sequence[str]] = ends,
            tol: float = 0.12, source: bool = True, allow: Iterable = ()) -> list[Problem]:
    """Every edge whose tip is not at its target's outline (or, with ``source``, whose tail is not at its source's).

    "At" means within ``tol`` of the outline, outside or inside -- a connector stops a
    small gap (0.08 cm) short. Pass ``source=False`` where edges leave a shared bus
    trunk rather than the source box. Edges whose ends are not boxes are skipped.
    """
    allowed = set(allow)
    out = []
    for role in sorted(ed):
        joined = ends(role)
        if role in allowed or len(joined) != 2 or not all(name in bx for name in joined):
            continue
        tail, tip = _tail_and_tip(ed[role])
        for which, point, name in (("tail", tail, joined[0]), ("tip", tip, joined[1])):
            if which == "tail" and not source:
                continue
            gap = _signed_distance(point, bx[name])
            if abs(gap) > tol:
                where = "short of" if gap > 0 else "inside"
                out.append(Problem("arrow end", (role, which), f"{abs(gap):.2f} cm {where} {name}"))
    return out


def split_arrows(ed: Mapping[str, list], *, allow: Iterable = ()) -> list[Problem]:
    """Every edge drawn as more than one piece, or with other than one arrow head.

    A bent arrow must be one polyline: a polyline plus a separate arrow, or two
    chained pieces, leaves a stray head or a visible joint.
    """
    allowed = set(allow)
    out = []
    for role in sorted(ed):
        if role in allowed:
            continue
        pieces = ed[role]
        heads = sum(is_headed(it) for it in pieces)
        if len(pieces) > 1:
            out.append(Problem("split arrow", (role,), f"{len(pieces)} pieces"))
        if heads != 1:
            out.append(Problem("arrow heads", (role,), f"{heads} headed pieces"))
    return out


# ---------------------------------------------------------------- label fit (LaTeX)

_MARK = "VAFTLQA"
_ANCHOR = {  # where the anchor sits on the node rectangle, as fractions of (width, height) from its centre
    "center": (0.0, 0.0), "north": (0.0, 0.5), "south": (0.0, -0.5), "east": (0.5, 0.0), "west": (-0.5, 0.0),
    "north east": (0.5, 0.5), "north west": (-0.5, 0.5), "south east": (0.5, -0.5), "south west": (-0.5, -0.5),
}
_DIM = r"(-?[\d.]+)pt"
_MEASURE = re.compile(rf"^{_MARK} (\d+) (outer|inner) {_DIM} {_DIM} {_DIM}$")
_OVERFULL = re.compile(r"^Overfull \\hbox \(([\d.]+)pt too wide\)")


_DOCUMENTCLASS = re.compile(r"^\\documentclass\[[^\]]*\]\{standalone\}\s*$", re.MULTILINE)


def _preamble() -> str:
    """The template's preamble -- fonts, colours, styles, macros -- on ``article`` instead of ``standalone``.

    ``standalone``'s ``tikz`` option turns every picture into a page of its own, which
    breaks a picture set inside ``\\sbox``; the base font size (10pt) is the same.
    """
    text = _render.template()
    text = text[:text.index("\\begin{document}")]
    text, n = _DOCUMENTCLASS.subn(lambda _: "\\documentclass{article}\n\\usepackage{tikz}", text, count=1)
    if n != 1:
        raise RuntimeError("the diagram template no longer opens with \\documentclass[...]{standalone}")
    return text


def measure_labels(labels: Sequence[Label]) -> tuple[dict[int, dict], dict[int, list[str]]]:
    """Set every label in one batched ``latex`` run with the diagram template's preamble.

    Returns ``{i: {"outer": (w, h), "inner": (w, h), "overfull": [pt, ...]}}`` in cm --
    ``outer`` the node as drawn (its own inner sep), ``inner`` its content (inner sep 0)
    -- and ``{i: [TeX error lines]}`` for labels TeX rejected, ``-1`` for the preamble.
    """
    body = ["\\begin{document}", "\\newsavebox{\\vaftlqa}"]
    for i, label in enumerate(labels):
        style = f"{label.style},draw=none,fill=none,outer sep=0pt"
        for which, extra in (("outer", ""), ("inner", ",inner sep=0pt")):
            body += [f"\\typeout{{{_MARK}BEGIN {i} {which}}}",
                     f"\\sbox{{\\vaftlqa}}{{\\tikz\\node[{style}{extra}]{{{label.text}}};}}",
                     (f"\\typeout{{{_MARK} {i} {which} \\the\\wd\\vaftlqa\\space\\the\\ht\\vaftlqa\\space"
                     f"\\the\\dp\\vaftlqa}}")]
    body.append("\\end{document}")
    document = _preamble() + "\n".join(body) + "\n"
    result: dict[int, dict] = {}
    errors: dict[int, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="vaft-lqa-") as tmp:
        cwd = Path(tmp)
        (cwd / "lqa.tex").write_text(document, encoding="utf-8")
        try:
            subprocess.run(["latex", "-interaction=nonstopmode", "-no-shell-escape", "lqa.tex"], check=False,
                           cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        except subprocess.TimeoutExpired:
            errors[-1] = ["latex timed out after 600 s"]
        log = (cwd / "lqa.log").read_text(encoding="utf-8", errors="replace") if (cwd / "lqa.log").exists() else ""
    current, last = None, -1  # the label being set, and the last one finished (-1: the preamble)
    for line in log.splitlines():
        if line.startswith(f"{_MARK}BEGIN "):
            current = int(line.split()[1])
            result.setdefault(current, {"overfull": []})
            continue
        m = _MEASURE.match(line)
        if m:
            i, which = int(m.group(1)), m.group(2)
            w, ht, dp = (float(m.group(k)) / _PT_PER_CM for k in (3, 4, 5))
            result.setdefault(i, {"overfull": []})[which] = (w, ht + dp)
            current, last = None, i
            continue
        m = _OVERFULL.match(line)
        if m and current is not None:
            result[current]["overfull"].append(float(m.group(1)))
        elif line.startswith("! "):  # outside a label's markers: the last label set, or the preamble
            errors.setdefault(current if current is not None else last, []).append(line)
    return result, errors


def label_fit(d, *, pad: float = _PAD, tol: float = 0.02, prefix: str = "node:") -> list[Problem]:
    """Every node label that does not fit inside its box less ``pad``, as LaTeX sets it.

    One ``latex`` run per diagram measures each label's content box; a line that
    overflows its ``text width`` (``Overfull \\hbox``) is a problem too. A
    :func:`~vaft.diagram._concept.box` label's text width is its box less ``pad``,
    so the content box catches vertical spill and the overfull line horizontal
    spill. Skips the calling test when ``latex`` or ``dvisvgm`` is missing.
    """
    if not HAS_TEX:
        pytest.skip("latex and dvisvgm are not installed")
    bx = boxes(d, prefix)
    pairs = [(name, item) for item in _scene(d).items if isinstance(item, Label)
             for name in [(item.role or "")[len(prefix):]] if (item.role or "").startswith(prefix) and name in bx]
    if not pairs:
        return []
    sizes, errors = measure_labels([label for _, label in pairs])
    out = [Problem("label error", ("preamble/unattributed",), errors[-1][0])] if -1 in errors else []
    for i, (name, label) in enumerate(pairs):
        what = (name, label.text[:40])
        if label.anchor not in _ANCHOR:
            out.append(Problem("label anchor unsupported", what, label.anchor))
            continue
        if i in errors:
            out.append(Problem("label error", what, errors[i][0]))
            continue
        size = sizes.get(i, {})
        if "outer" not in size or "inner" not in size:
            out.append(Problem("label unmeasured", what))
            continue
        too_wide = [pt for pt in size["overfull"] if pt / _PT_PER_CM > tol]
        if too_wide:
            out.append(Problem("label overfull", what, f"{max(too_wide):.1f}pt too wide"))
        (ow, oh), (iw, ih) = size["outer"], size["inner"]
        fx, fy = _ANCHOR[label.anchor]
        cx, cy = label.at[0] - fx * ow, label.at[1] - fy * oh  # the node's centre
        rect, inner = bx[name], (cx - 0.5 * iw, cx + 0.5 * iw, cy - 0.5 * ih, cy + 0.5 * ih)
        spill = max(rect.x0 + pad - inner[0], inner[1] - (rect.x1 - pad),
                    rect.y0 + pad - inner[2], inner[3] - (rect.y1 - pad))
        if spill > tol:
            out.append(Problem("label overflow", what,
                               f"text {iw:.2f} x {ih:.2f} cm spills {spill:.2f} cm past the {pad:g} cm padding "
                               f"of a {rect.x1 - rect.x0:.2f} x {rect.y1 - rect.y0:.2f} cm box"))
    return out


# ---------------------------------------------------------------- orchestration


def check_layout(d, *, fit: bool = False, node_prefix: str = "node:", edge_prefix: str = "edge:",
                 extra_lines: Mapping[str, list] | None = None, allow_overlaps: Iterable = (),
                 allow_crossings: Iterable = (), allow_splits: Iterable = (), reach_source: bool = True,
                 **fit_kw) -> list[Problem]:
    """All geometric checks on ``d``; ``fit=True`` adds :func:`label_fit` (needs TeX).

    ``extra_lines`` adds line roles that must avoid foreign boxes but are not arrows
    (a shared bus trunk): they join the crossing check, not the split-arrow or reach
    check. ``reach_source=False`` where edges leave such a trunk, not the source box;
    ``allow_splits`` roles are exempt from the reach check too.
    """
    bx = boxes(d, node_prefix)
    ed = edges(d, edge_prefix)
    out = overlaps(bx, allow=allow_overlaps)
    out += crossings(bx, {**ed, **(extra_lines or {})}, allow=allow_crossings)
    out += split_arrows(ed, allow=allow_splits)
    out += reaches(bx, ed, source=reach_source, allow=allow_splits)
    if fit:
        out += label_fit(d, prefix=node_prefix, **fit_kw)
    return out


def assert_clean(problems: Sequence[Problem], context: str = "") -> None:
    """Fail with every problem listed, one per line."""
    if problems:
        head = f"{len(problems)} layout problem(s)" + (f" in {context}" if context else "")
        raise AssertionError(head + ":\n" + "\n".join(f"  {p}" for p in problems))
