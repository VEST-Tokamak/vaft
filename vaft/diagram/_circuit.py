"""Circuit and coil symbols as plain scene polylines, for the magnetic-sensor diagrams.

Resistor, inductor, capacitor, voltage source, ground, operational
amplifier and a pick-up coil drawn as a wound spring -- every one a short list of
:class:`~vaft.diagram._scene.Polyline` items in centimetres with inline
TikZ options, so no package (``circuitikz``) and no template style is
needed and the shared ``standalone.tex`` stays untouched.  The inductive
sensor family (#2385) draws its schematic from these, and the coil
families that build on it (#2386-#2392) import them rather than redraw.

Two-terminal elements run from terminal ``a`` to terminal ``b`` in any
direction; the symbol body is centred between them and straight leads fill
the rest, so a caller places terminals and wires them with :func:`wire`.

Conductors carry the caller's ``role``; the parts of a symbol that leads end
on by construction -- capacitor plates, the amplifier outline and its input
signs, the earth bars -- carry ``role + ":plate"``, ``":body"``, ``":sign"`` or
``":bar"``, so a wiring check (no unmarked crossing, a junction dot at every
T-join) can look at the conductors alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ._scene import Marker, Polyline

Point = Tuple[float, float]

#: a conductor: wires, leads and symbol bodies [inline TikZ options]
WIRE = "black,line width=0.9pt"
#: a filled junction dot where three or more conductors meet
JUNCTION = "black"
#: an element left out of the simple model, drawn dashed (a leak resistor, a parasitic)
OPTIONAL = "black!60,densely dashed,line width=0.8pt"


def _frame(a: Point, b: Point, body: float):
    """Unit vector along a->b, its left normal, and the two ends of a centred body of length ``body``."""
    pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    length = float(np.hypot(*(pb - pa)))
    if length < body:
        raise ValueError(f"terminals {length:.2f} cm apart cannot hold a {body:.2f} cm symbol")
    u = (pb - pa) / length
    n = np.array([-u[1], u[0]])
    mid = 0.5 * (pa + pb)
    return pa, pb, u, n, mid - 0.5 * body * u, mid + 0.5 * body * u


def wire(points: Sequence[Point], *, style: str = WIRE, role: str = "circuit") -> Polyline:
    """A conductor through ``points``: one polyline, so a bend is one path."""
    return Polyline.of(points, style, role=role)


def junction(at: Point, *, role: str = "circuit") -> Marker:
    """A filled dot marking a connection."""
    return Marker(tuple(map(float, at)), "o", JUNCTION, role=role)


def resistor(a: Point, b: Point, *, body: float = 0.9, amplitude: float = 0.14, peaks: int = 6,
             style: str = WIRE, role: str = "circuit") -> List[Polyline]:
    """A zig-zag resistor between terminals ``a`` and ``b``, drawn as one polyline with its leads."""
    pa, pb, u, n, s0, s1 = _frame(a, b, body)
    t = np.linspace(0.0, 1.0, 2 * peaks + 1)
    offsets = np.zeros_like(t)
    offsets[1:-1] = amplitude * np.where(np.arange(1, 2 * peaks) % 2 == 1, 1.0, -1.0)
    zig = s0[None, :] + t[:, None] * (s1 - s0)[None, :] + offsets[:, None] * n[None, :]
    return [Polyline.of(np.vstack([pa, zig, pb]), style, role=role)]


def inductor(a: Point, b: Point, *, body: float = 1.0, loops: int = 4, style: str = WIRE,
             role: str = "circuit") -> List[Polyline]:
    """An inductor of ``loops`` semicircular humps on the left of a->b, with its leads, as one polyline."""
    pa, pb, u, n, s0, s1 = _frame(a, b, body)
    r = 0.5 * body / loops
    points = [pa]
    for k in range(loops):
        centre = s0 + (2 * k + 1) * r * u
        theta = np.linspace(np.pi, 0.0, 17)
        points.extend(centre[None, :] + r * (np.cos(theta)[:, None] * u[None, :] + np.sin(theta)[:, None] * n[None, :]))
    points.append(pb)
    return [Polyline.of(np.vstack(points), style, role=role)]


def capacitor(a: Point, b: Point, *, gap: float = 0.16, plate_length: float = 0.55, style: str = WIRE,
              role: str = "circuit") -> List[Polyline]:
    """Two parallel plates across a->b, each with its lead."""
    pa, pb, u, n, s0, s1 = _frame(a, b, gap)
    half = 0.5 * plate_length * n
    plate = f"{role}:plate"   # the leads end on the plates by construction: a wiring check skips them
    return [Polyline.of([pa, s0], style, role=role), Polyline.of([s0 - half, s0 + half], style, role=plate),
            Polyline.of([s1 - half, s1 + half], style, role=plate), Polyline.of([s1, pb], style, role=role)]


def ground(at: Point, *, lead: float = 0.0, width: float = 0.5, style: str = WIRE,
           role: str = "circuit") -> List[Polyline]:
    """An earth symbol hanging below ``at``: an optional vertical lead and three shrinking bars."""
    x, y = map(float, at)
    items: List[Polyline] = []
    if lead > 0:
        items.append(Polyline.of([(x, y), (x, y - lead)], style, role=role))
        y -= lead
    for k, frac in enumerate((1.0, 0.62, 0.26)):
        h = 0.5 * width * frac
        items.append(Polyline.of([(x - h, y - 0.12 * k), (x + h, y - 0.12 * k)], style, role=f"{role}:bar"))
    return items


@dataclass(frozen=True)
class OpAmp:
    """An operational-amplifier triangle and where to wire it."""

    items: Tuple[Polyline, ...]
    terminals: Dict[str, Point]
    """``"minus"``, ``"plus"`` and ``"out"`` [cm]."""


def opamp(at: Point, *, width: float = 1.1, height: float = 1.2, style: str = WIRE, role: str = "circuit") -> OpAmp:
    """A right-pointing amplifier triangle with its left edge centred at ``at``.

    The inverting input sits a quarter-height above the centre line and the
    non-inverting one a quarter below; the small ``-``/``+`` marks are drawn
    as strokes, not text, so they never need a label to fit.
    """
    x, y = map(float, at)
    h = 0.5 * height
    # the outline is a symbol, not a conductor: inputs end on it by construction
    tri = Polyline.of([(x, y + h), (x + width, y), (x, y - h)], style, role=f"{role}:body", closed=True)
    minus, plus = (x, y + 0.5 * h), (x, y - 0.5 * h)
    m = 0.1
    sign = f"{role}:sign"   # the input signs are glyphs, not conductors: a wiring check skips them
    marks = [Polyline.of([(x + 0.12, minus[1]), (x + 0.12 + 2 * m, minus[1])], style, role=sign),
             Polyline.of([(x + 0.12, plus[1]), (x + 0.12 + 2 * m, plus[1])], style, role=sign),
             Polyline.of([(x + 0.12 + m, plus[1] - m), (x + 0.12 + m, plus[1] + m)], style, role=sign)]
    return OpAmp((tri, *marks), {"minus": minus, "plus": plus, "out": (x + width, y)})


def pickup_coil(centre: Point, *, length: float = 1.6, radius: float = 0.4, turns: int = 6,
                style: str = WIRE, role: str = "circuit") -> List[Polyline]:
    """A wound pick-up coil seen from the side: a helix in oblique view, its axis along x.

    The axis of the winding is horizontal; the field it senses is along that
    axis, so a caller draws the field arrow through it.
    """
    x0, y0 = map(float, centre)
    t = np.linspace(0.0, 2 * np.pi * turns, 48 * turns + 1)
    tilt = 0.25 * radius  # half-width of each turn's ellipse; above the pitch, turns read as loops
    pitch = (length - 2 * tilt) / (2 * np.pi * turns)
    x = x0 - 0.5 * length + tilt + pitch * t + tilt * np.sin(t)
    y = y0 + radius * np.cos(t)
    return [Polyline.of(np.c_[x, y], style, role=role)]


def emf_source(a: Point, b: Point, *, radius: float = 0.3, style: str = WIRE, role: str = "circuit") -> List[Polyline]:
    """An ideal voltage source between ``a`` (its ``+`` terminal) and ``b``: a circle with signs, and its leads.

    The circle and the signs carry ``role + ":body"`` and ``":sign"``; the
    leads end on the circle by construction.
    """
    pa, pb, u, n, s0, s1 = _frame(a, b, 2 * radius)
    centre = 0.5 * (s0 + s1)
    theta = np.linspace(0.0, 2 * np.pi, 65)       # 64 steps: the lead ends are vertices of the circle
    ring = centre[None, :] + radius * (np.cos(theta)[:, None] * u[None, :] + np.sin(theta)[:, None] * n[None, :])
    m = 0.08
    plus_at, minus_at = centre - 0.5 * radius * u, centre + 0.5 * radius * u
    ex, ey = np.array([1.0, 0.0]), np.array([0.0, 1.0])   # signs stay upright in any orientation
    sign = f"{role}:sign"
    return [Polyline.of([pa, s0], style, role=role), Polyline.of(ring, style, role=f"{role}:body", closed=True),
            Polyline.of([plus_at - m * ex, plus_at + m * ex], style, role=sign),
            Polyline.of([plus_at - m * ey, plus_at + m * ey], style, role=sign),
            Polyline.of([minus_at - m * ex, minus_at + m * ex], style, role=sign),
            Polyline.of([s1, pb], style, role=role)]
