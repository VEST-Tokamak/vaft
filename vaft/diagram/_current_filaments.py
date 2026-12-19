"""Current filament methods, part 1: the equivalent ring, its response, its singularity and its lattice (#2468).

``toroidal_current_filament``
    a toroidal current filament is a coaxial ring; a continuous $J_\\phi(R, Z)$
    is lumped into such rings, keeping the total current and the centroid,
    and one magnified boundary cell shows how;
``current_filament_magnetic_response``
    every sensor reads a linear superposition of ring Green functions over the
    plasma filaments, the PF coils and the passive wall: one response matrix,
    drawn from the computed kernels, read by column and by row;
``filament_singularity_regularization``
    the ideal ring's field diverges as $1/d$ and its flux logarithmically; a
    finite uniform core keeps both finite, as Ampere's law on a loop of radius
    $d$ shows;
``filament_lattice_phase_error``
    a core on a lattice of rings carries a lattice-phase error that
    fractional cell weights suppress by keeping the total current.

The distributed truth is the analytic limited Solov'ev equilibrium of
``vaft.process.equilibrium.solovev_example``; the rings, coils and sensors
are a machine-independent toy around it.  Every number drawn comes from
``vaft.process.equilibrium.filament_flux_and_field`` (full weber,
``psi_per_radian=False``), ``discrete_current_moments`` and
``vaft.formula.green.straight_filament_core_field``.

Each figure carries one message, stated first in its builder's docstring. The
figures carry no citations; the references are here and in each builder, and the
longer explanations are in the Diagrams guide.

References
----------
.. [1] J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999),
       Sec. 5.3 (field of a straight current) and Sec. 5.5 (vector potential
       of a circular current loop).
.. [2] W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed., McGraw-Hill
       (1968), Sec. 7.10 (field of a circular loop) and Sec. 8.10
       (self-inductance of a circular ring).
.. [3] O. Sauter and S. Yu. Medvedev, "Tokamak coordinate conventions:
       COCOS", *Comput. Phys. Commun.* 184, 293 (2013) -- flux sign and 2 pi.
.. [4] Issue #2468, current filament methods (VEST-Tokamak/vaft).
"""

from __future__ import annotations

import copy
import math
from functools import lru_cache
from typing import List, Tuple

import numpy as np

from vaft.formula.constants import MU0
from vaft.formula.green import green_br_bz_exact, green_psi_exact, straight_filament_core_field
from vaft.formula.magnetics import project_poloidal_field

from ._chart import CHART_HEIGHT, CHART_WIDTH, Chart, render_chart
from ._projection import camera, project, split
from ._render import Diagram
from ._scene import Arrow, Label, Polyline, Scene

#: drawing scale of the (R, Z) panels [cm per m]
_S = 9.0
#: 3-D view scale [cm per m]
_S3 = 7.5
#: lumping lattice of ``toroidal_current_filament``: (columns in R, rows in Z)
_LUMP = (4, 6)
#: the boundary cell magnified in panel (d): (column, row) of the lumping lattice
_ZOOM_CELL = (2, 5)
#: the toy machine of ``current_filament_magnetic_response`` [m]
_VESSEL = (0.10, 0.75, -0.62, 0.62)
_PF_COILS = ((0.86, 0.50), (0.86, 0.18), (0.86, -0.18), (0.86, -0.50))
_WALL_PER_SIDE = 3
#: flux loops just inside the vessel, and probes (position, DD poloidal_angle) on a ring inside them
_FLUX_LOOPS = ((0.13, 0.40), (0.13, 0.0), (0.13, -0.40), (0.72, 0.40), (0.72, 0.0), (0.72, -0.40))
_N_PROBES = 8
#: the source column and sensor row the response figure singles out: PF2 and P3 (0-based)
_HIGHLIGHT_PF, _HIGHLIGHT_PROBE = 1, 2


def _check_labels(labels) -> bool:
    if not isinstance(labels, bool):
        raise ValueError(f"labels must be True or False, not {labels!r}")
    return labels


def _cm(pts, offset=(0.0, 0.0), scale: float = _S) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return np.stack([offset[0] + scale * pts[..., 0], offset[1] + scale * pts[..., 1]], -1)


def _chart_items(scene: Scene, offset=(0.0, 0.0)) -> List:
    """A chart's items, shifted, with its axis titles at the size of the annotations and panel titles."""
    out = []
    for item in scene.transformed(offset=offset).items:
        if isinstance(item, Label) and item.style in ("xlabel", "ylabel"):
            item = Label(item.at, item.text, item.style + ",font=\\large", item.anchor, item.role)
        out.append(item)
    return out


def _clip_strip(polygon: np.ndarray, r_lo: float, r_hi: float) -> np.ndarray:
    """The part of a closed (R, Z) polygon with ``r_lo <= R <= r_hi`` (Sutherland--Hodgman, two half-planes)."""
    pts = [tuple(p) for p in polygon]
    for edge, sign in ((r_lo, 1.0), (r_hi, -1.0)):
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            cur_in, prev_in = sign * (cur[0] - edge) >= 0.0, sign * (prev[0] - edge) >= 0.0
            if cur_in != prev_in:
                t = (edge - prev[0]) / (cur[0] - prev[0])
                out.append((edge, prev[1] + t * (cur[1] - prev[1])))
            if cur_in:
                out.append(cur)
        pts = out
        if not pts:
            return np.zeros((0, 2))
    return np.array(pts)


# ---------------------------------------------------------------------------
# the distributed truth and its equivalent rings
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def distributed_current() -> dict:
    """The limited Solov'ev equilibrium's $J_\\phi$ on its grid, its LCFS cell weights and its axis."""
    from vaft.process._equilibrium_moments import _flux_function_current
    from vaft.process.equilibrium import fractional_cell_weights_from_boundary, solovev_example

    eq = solovev_example("limited")
    r, z = np.asarray(eq.r, dtype=float), np.asarray(eq.z, dtype=float)
    weights = fractional_cell_weights_from_boundary(r, z, eq.lcfs.r, eq.lcfs.z)
    j_all = _flux_function_current(eq)
    j = np.where(weights > 0, j_all, 0.0)
    cells = j * weights * np.gradient(r)[:, None] * np.gradient(z)[None, :]
    return {"r": r, "z": z, "j": j, "j_all": j_all, "cells": cells, "lcfs": np.stack([eq.lcfs.r, eq.lcfs.z], -1),
            "axis": (float(eq.magnetic_axis[0]), float(eq.magnetic_axis[1])), "ip": float(eq.ip)}


@lru_cache(maxsize=None)
def equivalent_filaments(columns: int = _LUMP[0], rows: int = _LUMP[1]) -> dict:
    """The distributed current lumped into rings on a coarse lattice.

    Each lattice cell's current goes to one ring at that cell's current
    centroid, so the total current and the centroid of the whole are kept
    exactly; the second moments shrink by the variance inside each cell.
    """
    from vaft.process.equilibrium import discrete_current_moments

    truth = distributed_current()
    rm, zm = np.meshgrid(truth["r"], truth["z"], indexing="ij")
    cells = truth["cells"]
    lcfs = truth["lcfs"]
    # Rounded so that grid points sitting on an edge are binned the same way on every
    # platform: the LCFS extremes differ in the last ulp between libm builds, which put the
    # midplane edge of this up-down symmetric equilibrium at +-1e-17 and moved the z = 0
    # grid row between the two middle rows (Linux vs macOS), changing the diagrams.
    r_edges = np.round(np.linspace(lcfs[:, 0].min(), lcfs[:, 0].max(), columns + 1), 12)
    z_edges = np.round(np.linspace(lcfs[:, 1].min(), lcfs[:, 1].max(), rows + 1), 12)
    ir = np.clip(np.searchsorted(r_edges, rm, side="right") - 1, 0, columns - 1)
    iz = np.clip(np.searchsorted(z_edges, zm, side="right") - 1, 0, rows - 1)
    rf, zf, cur = [], [], []
    for a in range(columns):
        for b in range(rows):
            mask = (ir == a) & (iz == b) & (cells != 0.0)
            current = float(cells[mask].sum())
            if mask.any() and current != 0.0:
                rf.append(float((cells[mask] * rm[mask]).sum() / current))
                zf.append(float((cells[mask] * zm[mask]).sum() / current))
                cur.append(current)
    rf, zf, cur = np.array(rf), np.array(zf), np.array(cur)
    keep = cells != 0.0
    lumped = discrete_current_moments(rf, zf, cur, max_order=2)
    full = discrete_current_moments(rm[keep], zm[keep], cells[keep], max_order=2)
    return {"r": rf, "z": zf, "current": cur, "lumped": lumped, "distributed": full,
            "r_edges": r_edges, "z_edges": z_edges}


# ---------------------------------------------------------------------------
# shared drawing helpers
# ---------------------------------------------------------------------------

#: annotation, caption and legend text, sized to read like the DX-core figures at page width
_TEXT = "small label,font=\\large"
#: panel titles
_TITLE = "label,font=\\large"
#: tick numbers of the hand-drawn scales
_TICK = "ticklabel"
_SCALE = "black!70,line width=0.6pt"


def _disc(centre, radius: float, style: str, role: str, n: int = 24) -> Polyline:
    """A filled circle of ``radius`` [cm] as a closed polygon (markers whose size carries meaning)."""
    t = np.linspace(0.0, 2.0 * math.pi, n + 1)[:-1]
    c = np.asarray(centre, dtype=float)
    return Polyline.of(c + radius * np.column_stack([np.cos(t), np.sin(t)]), style, role=role, closed=True)


def _axis_dot(at, role: str = "magnetic_axis") -> Polyline:
    """The magnetic axis: a large blue dot with a white rim, legible over shading."""
    return _disc(at, 0.17, "fill=islandblue,draw=white,line width=0.8pt", role)


def _centroid_cross(at, role: str = "current_centroid") -> List[Polyline]:
    """The current centroid: a large dark cross."""
    x, y = float(at[0]), float(at[1])
    s = 0.21
    style = "draw=islanddark,line width=1.8pt"
    return [Polyline.of([(x - s, y - s), (x + s, y + s)], style, role=role),
            Polyline.of([(x - s, y + s), (x + s, y - s)], style, role=role)]


def _square(centre, half: float, style: str, role: str) -> Polyline:
    x, y = float(centre[0]), float(centre[1])
    return Polyline.of([(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)],
                       style, role=role, closed=True)


# ---------------------------------------------------------------------------
# toroidal_current_filament
# ---------------------------------------------------------------------------


def _ring(radius: float, height: float, n: int = 241) -> np.ndarray:
    p = np.linspace(0.0, 2.0 * math.pi, n)
    return np.stack([radius * np.cos(p), radius * np.sin(p), np.full_like(p, height)], -1)


def _r_scale(items: List, x0: float, y: float, values=(0.2, 0.4, 0.6)) -> None:
    """A major-radius scale under an (R, Z) panel whose R = 0 sits at ``x0`` [cm]."""
    items.append(Polyline.of([(x0 + _S * (values[0] - 0.03), y), (x0 + _S * (values[-1] + 0.03), y)], _SCALE,
                             role="r_scale"))
    for rv in values:
        xx = x0 + _S * rv
        items.append(Polyline.of([(xx, y), (xx, y - 0.13)], _SCALE, role="r_scale"))
        items.append(Label((xx, y - 0.2), f"${rv:.1f}$", _TICK, anchor="north", role="ticks"))
    items.append(Label((x0 + _S * (values[-1] + 0.03) + 0.15, y), "$R$ [m]", _TICK, anchor="west", role="ticks"))


def toroidal_current_filament(*, labels: bool = True) -> Diagram:
    r"""A distributed toroidal current is replaced by coaxial rings that keep $I_p$ and the current centroid.

    The one message: a filament is a ring, and a handful of rings can stand
    for a continuous $J_\phi$ while keeping its total current and its centroid
    exactly.

    (a) One filament in 3-D: a ring of radius $R_k$ at height $Z_k$ about the
    symmetry axis, carrying $I_k$ in $+\phi$, inside the plasma torus (the
    LCFS revolved, thin lines). (b) The continuous toroidal current density
    of the limited Solov'ev equilibrium, shaded inside its LCFS (darker is
    larger; for this family it varies with $R$ only). (c) The same current
    lumped into 24 rings, one per cell of a 4 x 6 lattice, each at its cell's
    current centroid -- which is why rings in cells cut by the boundary sit
    off the cell centre. Dot area is proportional to the ring current; the two
    outboard corner cells hold almost none (0.04 % each) and are drawn at a
    minimum size. (d) One boundary cell magnified (outlined in (c)): the
    plasma covers only part of it, so the ring carries
    $I_k = \int_\mathrm{cell} J_\phi\,dA$ and sits at the current-weighted
    centroid $(R_k, Z_k) = I_k^{-1}\int_\mathrm{cell} (R, Z)\,J_\phi\,dA$,
    away from the geometric cell centre. Kept: $\sum_k I_k = I_p$ and the
    centroid (``discrete_current_moments`` of the rings returns the
    distributed values exactly). Lost: the distribution inside each cell, so
    the second and higher moments. The magnetic axis (dot) belongs to the
    reference equilibrium and is not kept by the rings; the centroid (cross)
    lies inboard of it, because a moment of $J_\phi$ is not the extremum of
    $\psi$. The red ring is the one drawn in (a).

    References
    ----------
    .. [1] J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999),
           Sec. 5.5 (circular current loop).
    """
    labels = _check_labels(labels)
    truth = distributed_current()
    fil = equivalent_filaments()
    lcfs = truth["lcfs"]
    items: List = []

    # (a) 3-D: the plasma torus as the revolved LCFS, and one filament ring
    view, u, _ = camera()
    az = math.atan2(view[1], view[0])
    for ph in (az + 0.5 * math.pi, az - 0.5 * math.pi):                    # meridians seen in true shape
        pts = np.stack([lcfs[:, 0] * math.cos(ph), lcfs[:, 0] * math.sin(ph), lcfs[:, 1]], -1)
        items.append(Polyline.of(project(pts, _S3), "surface", role="plasma_torus", closed=True))
    i_top, i_bottom = int(np.argmax(lcfs[:, 1])), int(np.argmin(lcfs[:, 1]))
    for (radius, height), outer in (((lcfs[:, 0].max(), 0.0), True), ((lcfs[:, 0].min(), 0.0), False),
                                    (tuple(lcfs[i_top]), True), (tuple(lcfs[i_bottom]), True)):
        ring = _ring(radius, height)
        front = ring[:, :2] @ view[:2] > 0
        items += split(project(ring, _S3), front if outer else ~front, "surface", "mesh hidden", "plasma_torus")
    k = int(np.argmax(fil["r"] - 0.3 * np.abs(fil["z"] - 0.15)))  # an outboard, slightly raised filament
    rk, zk = float(fil["r"][k]), float(fil["z"][k])
    ring = _ring(rk, zk)
    items += split(project(ring, _S3), ring[:, :2] @ view[:2] > 0, "current ring,line width=1.8pt",
                   "current ring back", "filament_ring")
    p0 = az + 0.35                                                         # +phi on the front of the ring
    tip = np.array([rk * math.cos(p0), rk * math.sin(p0), zk])
    tangent = np.array([-math.sin(p0), math.cos(p0), 0.0])
    items.append(Arrow(tuple(project(tip - 0.08 * tangent, _S3)), tuple(project(tip + 0.08 * tangent, _S3)),
                       "vector,driftred!80!black,line width=1.6pt", role="filament_current"))
    axis_lo, axis_hi = project(np.array([0.0, 0.0, -0.5]), _S3), project(np.array([0.0, 0.0, 0.56]), _S3)
    items.append(Arrow(tuple(axis_lo), tuple(axis_hi), "frame axis arrow", role="symmetry_axis"))
    ph_r = az + 0.5 * math.pi                                              # the right-hand meridian
    centre = project(np.array([0.0, 0.0, zk]), _S3)
    on_ring = project(np.array([rk * math.cos(ph_r), rk * math.sin(ph_r), zk]), _S3)
    items.append(Arrow(tuple(centre), tuple(on_ring), "width arrow", role="filament_radius", both=True))
    items.append(_disc(on_ring, 0.11, "fill=driftred,draw=none", "filament_section"))

    # (b) and (c): R-Z panels
    r_lo, r_hi = float(lcfs[:, 0].min()), float(lcfs[:, 0].max())
    x_b = 0.62 * _S3 + 2.4 - _S * r_lo
    x_c = x_b + _S * (r_hi - r_lo) + 3.4
    j_all = np.abs(truth["j_all"][:, truth["z"].size // 2])
    strips = np.linspace(r_lo, r_hi, 25)
    jmax = float(np.max(np.interp(strips, truth["r"], j_all)))
    for lo, hi in zip(strips[:-1], strips[1:]):
        piece = _clip_strip(lcfs, lo, hi)
        if len(piece) >= 3:
            shade = int(round(8 + 62 * float(np.interp(0.5 * (lo + hi), truth["r"], j_all)) / jmax))
            items.append(Polyline.of(_cm(piece, (x_b, 0.0)), f"fill=qblue!{shade},draw=none", role="current_density",
                                     closed=True))
    for x0, role in ((x_b, "distributed"), (x_c, "filaments")):
        items.append(Polyline.of(_cm(lcfs, (x0, 0.0)), "lcfs", role=f"lcfs:{role}", closed=True))
    for x in fil["r_edges"]:
        items.append(Polyline.of(_cm([(x, fil["z_edges"][0]), (x, fil["z_edges"][-1])], (x_c, 0.0)),
                                 "mesh hidden", role="lattice"))
    for y in fil["z_edges"]:
        items.append(Polyline.of(_cm([(fil["r_edges"][0], y), (fil["r_edges"][-1], y)], (x_c, 0.0)),
                                 "mesh hidden", role="lattice"))
    # dot area proportional to the ring current (with a floor, so near-empty corner cells stay visible)
    i_max = float(np.max(np.abs(fil["current"])))
    for i, (r, z, current) in enumerate(zip(fil["r"], fil["z"], fil["current"])):
        radius = max(0.06, 0.19 * math.sqrt(abs(float(current)) / i_max))
        colour = "driftred" if i == k else "islanddark"
        items.append(_disc(_cm((r, z), (x_c, 0.0)), radius, f"fill={colour},draw=none", "filament"))
    moments = fil["lumped"]
    for x0 in (x_b, x_c):
        items.append(_axis_dot(_cm(truth["axis"], (x0, 0.0))))
        items += _centroid_cross(_cm((moments.centroid_r, moments.centroid_z), (x0, 0.0)))
    x_gap0 = x_b + _S * r_hi + 0.4
    x_gap1 = x_c + _S * r_lo - 0.4
    items.append(Arrow((x_gap0, 0.0), (x_gap1, 0.0), "connector,line width=1.0pt", role="lumping"))
    top = _S * float(lcfs[:, 1].max()) + 0.5
    y_scale = _S * float(lcfs[:, 1].min()) - 0.45
    for x0 in (x_b, x_c):
        _r_scale(items, x0, y_scale)

    # (d) one boundary cell magnified: its current becomes one ring at its current centroid
    col, row = _ZOOM_CELL
    re0, re1 = float(fil["r_edges"][col]), float(fil["r_edges"][col + 1])
    ze0, ze1 = float(fil["z_edges"][row]), float(fil["z_edges"][row + 1])
    in_cell = (fil["r"] >= re0) & (fil["r"] <= re1) & (fil["z"] >= ze0) & (fil["z"] <= ze1)
    kz = int(np.flatnonzero(in_cell)[0])
    sz = 4.2 / max(re1 - re0, ze1 - ze0)                                   # cm per m in the zoom
    x_d0 = x_c + _S * r_hi + 2.6
    z_mid = 0.5 * (ze0 + ze1)

    def zoom(pts):
        pts = np.asarray(pts, dtype=float)
        return np.stack([x_d0 + sz * (pts[..., 0] - re0), sz * (pts[..., 1] - z_mid)], -1)

    box = [(re0, ze0), (re1, ze0), (re1, ze1), (re0, ze1)]
    items.append(Polyline.of(zoom(box), "fill=white,draw=black!60,line width=0.8pt", role="zoom_cell",
                             closed=True))
    plasma_in_cell = _clip_box(lcfs, re0, re1, ze0, ze1)
    cuts = np.linspace(re0, re1, 9)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        piece = _clip_strip(plasma_in_cell, lo, hi)
        if len(piece) >= 3:
            shade = int(round(8 + 62 * float(np.interp(0.5 * (lo + hi), truth["r"], j_all)) / jmax))
            items.append(Polyline.of(zoom(piece), f"fill=qblue!{shade},draw=none", role="zoom_current",
                                     closed=True))
    # the boundary inside the cell: the LCFS points in the box, as one run along the LCFS
    pad = 0.004
    near = ((lcfs[:, 0] >= re0 - pad) & (lcfs[:, 0] <= re1 + pad) & (lcfs[:, 1] >= ze0 - pad)
            & (lcfs[:, 1] <= ze1 + pad))
    start = int(np.flatnonzero(~near)[0])
    rolled, mask = np.roll(lcfs, -start, axis=0), np.roll(near, -start)
    idx = np.flatnonzero(mask)
    items.append(Polyline.of(zoom(rolled[idx[0]:idx[-1] + 1]), "lcfs", role="zoom_boundary"))
    centre_z = zoom((0.5 * (re0 + re1), z_mid))
    ring_z = zoom((fil["r"][kz], fil["z"][kz]))
    p = 0.24
    for a, b in (((-p, 0.0), (p, 0.0)), ((0.0, -p), (0.0, p))):
        items.append(Polyline.of([tuple(centre_z + a), tuple(centre_z + b)], "draw=black!70,line width=1.4pt",
                                 role="cell_centre"))
    items.append(Arrow(tuple(centre_z), tuple(ring_z), "leader", role="centroid_shift"))
    items.append(_disc(ring_z, 0.17, "fill=islanddark,draw=white,line width=0.6pt", "zoom_ring"))
    # the same cell outlined in (c), and the zoom's connectors
    items.append(Polyline.of(_cm(box, (x_c, 0.0)), "draw=black,line width=1.4pt", role="zoom_source",
                             closed=True))
    for zc in (ze1, ze0):
        items.append(Polyline.of([tuple(_cm((re1, zc), (x_c, 0.0))), tuple(zoom((re0, zc)))],
                                 "mesh hidden,dashed", role="zoom_connector"))

    if labels:
        offset = 1e3 * math.hypot(moments.centroid_r - truth["axis"][0], moments.centroid_z - truth["axis"][1])
        y_cap = y_scale - 1.0
        items += [
            Label((0.0, top + 0.9), "(a) a filament is a coaxial ring", _TITLE, anchor="south", role="title"),
            Label((x_b + _S * 0.5 * (r_lo + r_hi), top + 0.9), "(b) distributed $J_\\phi$", _TITLE,
                  anchor="south", role="title"),
            Label((x_c + _S * 0.5 * (r_lo + r_hi), top + 0.9), f"(c) {fil['r'].size} rings", _TITLE,
                  anchor="south", role="title"),
            Label(tuple(axis_hi + np.array([0.18, -0.15])), "$Z$", _TEXT, anchor="west", role="symmetry_axis"),
            Label(tuple(0.5 * (centre + on_ring) + np.array([0.0, 0.12])), "$R_k$", _TEXT, anchor="south",
                  role="filament_radius"),
            Label(tuple(on_ring + np.array([0.25, 0.0])), "$(R_k, Z_k)$", _TEXT, anchor="west",
                  role="filament_section"),
            Label(tuple(project(tip + 0.09 * tangent, _S3) + np.array([0.1, -0.1])), "$I_k$", _TEXT,
                  anchor="north west", role="filament_current"),
            Label((0.5 * (x_gap0 + x_gap1), 0.2), "lump", _TEXT, anchor="south", role="lumping"),
            Label((x_b + _S * 0.5 * (r_lo + r_hi), y_cap), "darker: larger $J_\\phi$", _TEXT, anchor="north",
                  role="current_density"),
            Label((x_c + _S * 0.5 * (r_lo + r_hi), y_cap), "same $I_p$, same centroid;\\\\ dot area $\\propto I_k$",
                  _TEXT + ",align=center", anchor="north", role="ring_count"),
        ]
        x_dm = x_d0 + 0.5 * sz * (re1 - re0)
        z_top = 0.5 * sz * (ze1 - ze0)
        items += [
            Label((x_dm, top + 0.9), "(d) one cell becomes one ring", _TITLE, anchor="south", role="title"),
            Label((centre_z[0] + 0.3, centre_z[1] + 0.12), "cell centre", _TEXT, anchor="south west",
                  role="cell_centre"),
            Label((ring_z[0] + 0.25, ring_z[1] - 0.15), "$(R_k, Z_k)$", _TEXT, anchor="north west", role="zoom_ring"),
            Label((x_dm, -z_top - 0.35),
                  "$I_k = \\int_\\mathrm{cell} J_\\phi\\, dA$\\\\[2pt]"
                  " $(R_k, Z_k) = \\frac{1}{I_k}\\int_\\mathrm{cell} (R, Z)\\, J_\\phi\\, dA$",
                  _TEXT + ",align=center", anchor="north", role="zoom_definition"),
            Label((x_dm, -z_top - 2.3),
                  "kept: $\\sum_k I_k = I_p$ and the centroid\\\\ lost: $J_\\phi$ inside each cell,\\\\"
                  " so the second and higher moments",
                  _TEXT + ",align=center", anchor="north", role="kept_lost"),
        ]
        legend_y = y_cap - 1.75
        x_l = x_b + _S * r_lo - 0.4
        items.append(_axis_dot((x_l, legend_y), role="legend"))
        items.append(Label((x_l + 0.35, legend_y), "magnetic axis of the Solov'ev equilibrium (not kept by the rings)",
                           _TEXT, anchor="west", role="legend"))
        items += _centroid_cross((x_l, legend_y - 0.75), role="legend")
        items.append(Label((x_l + 0.35, legend_y - 0.75),
                           f"current centroid, {offset:.0f}\\,mm inboard of the axis (kept by the rings)",
                           _TEXT, anchor="west", role="legend"))
        items.append(_disc((0.0 - 2.6, legend_y), 0.11, "fill=driftred,draw=none", "legend"))
        items.append(Label((0.0 - 2.25, legend_y), "the ring of (a)", _TEXT, anchor="west", role="legend"))
    model = {"filament": (rk, zk, float(fil["current"][k])), "n_filaments": int(fil["r"].size),
             "lumped_total": fil["lumped"].total_current, "distributed_total": fil["distributed"].total_current,
             "lumped_centroid": (fil["lumped"].centroid_r, fil["lumped"].centroid_z),
             "distributed_centroid": (fil["distributed"].centroid_r, fil["distributed"].centroid_z),
             "axis": truth["axis"], "lumped_covariance": fil["lumped"].covariance,
             "distributed_covariance": fil["distributed"].covariance}
    return Diagram("toroidal_current_filament", Scene(tuple(items)), model=model)


# ---------------------------------------------------------------------------
# current_filament_magnetic_response
# ---------------------------------------------------------------------------


def _wall_elements() -> np.ndarray:
    """Passive wall elements: the vessel outline cut into equal segments, one ring at each midpoint."""
    r0, r1, z0, z1 = _VESSEL
    corners = [(r0, z0), (r1, z0), (r1, z1), (r0, z1), (r0, z0)]
    out = []
    for (a, b), (c, d) in zip(corners[:-1], corners[1:]):
        for t in (np.arange(_WALL_PER_SIDE) + 0.5) / _WALL_PER_SIDE:
            out.append((a + t * (c - a), b + t * (d - b)))
    return np.array(out)


#: centre and semi-axes of the probe ellipse [m]
_PROBE_ELLIPSE = (0.425, 0.25, 0.53)


def _probes() -> Tuple[np.ndarray, np.ndarray]:
    """Probe positions on an ellipse inside the flux loops, oriented tangentially (DD clockwise angle)."""
    t = (np.arange(_N_PROBES) + 0.5) * 2.0 * math.pi / _N_PROBES
    rc, ar, az = _PROBE_ELLIPSE
    pos = np.stack([rc + ar * np.cos(t), az * np.sin(t)], -1)
    tangent = np.stack([-ar * np.sin(t), az * np.cos(t)], -1)              # counter-clockwise in (R, Z)
    angle = np.arctan2(-tangent[:, 1], tangent[:, 0])                     # DD: clockwise from +R
    return pos, angle


@lru_cache(maxsize=None)
def response_model() -> dict:
    """Unit-current response of every sensor to every source, through ``filament_flux_and_field``."""
    from vaft.process.equilibrium import filament_flux_and_field

    fil = equivalent_filaments()
    sources = {
        "plasma": np.stack([fil["r"], fil["z"]], -1),
        "PF": np.array(_PF_COILS),
        "wall": _wall_elements(),
    }
    loops = np.array(_FLUX_LOOPS)
    probes, angles = _probes()
    columns, groups = [], []
    for group, xy in sources.items():
        for r, z in xy:
            psi, _, _ = filament_flux_and_field(r, z, 1.0, loops[:, 0], loops[:, 1], psi_per_radian=False)
            _, br, bz = filament_flux_and_field(r, z, 1.0, probes[:, 0], probes[:, 1], psi_per_radian=False)
            columns.append(np.concatenate([psi, project_poloidal_field(br, bz, angles)]))
            groups.append(group)
    matrix = np.array(columns).T                                          # rows: sensors; columns: sources
    # the plasma's own signals: the lumped rings at their currents
    plasma = matrix[:, [g == "plasma" for g in groups]] @ fil["current"]
    return {"sources": sources, "groups": tuple(groups), "loops": loops, "probes": probes, "angles": angles,
            "matrix": matrix, "plasma_signals": plasma, "n_loops": len(loops), "n_probes": len(probes)}


def current_filament_magnetic_response(*, labels: bool = True) -> Diagram:
    r"""Every sensor sees every source: one linear response matrix $G$ of ring Green functions.

    The one message: a flux loop or probe signal is $s_i = \sum_j G_{ij} I_j$
    over the plasma rings, the PF coils and the passive wall together,
    $\mathbf{s} = \mathbf{G}_p\mathbf{I}_p + \mathbf{G}_c\mathbf{I}_c + \mathbf{G}_w\mathbf{I}_w$,
    so the plasma part is found only after the PF and wall currents are
    accounted for.

    Left: the 24 equivalent plasma rings of ``toroidal_current_filament`` and
    their boundary, four PF coils, a passive wall cut into 12 ring elements,
    six flux loops L1-L6 and eight poloidal-field probes P1-P8, each probe
    drawn as an arrow along its positive sensitive direction (the IMAS DD
    ``poloidal_angle``, clockwise from $+R$). Right: the computed response
    $G_{ij}$ of sensor $i$ (rows, L1-L6 in Wb/A then P1-P8 in T/A) to a unit
    current in source $j$ (columns: plasma rings by column then row of the
    lumping lattice, PF coils top to bottom, wall elements counter-clockwise
    from the bottom inboard corner). Each row is divided by its largest
    $|G_{ij}|$, so the colour shows the pattern within a row, not the absolute
    size between rows. The plotted value $G_{ij}/\max_j|G_{ij}|$ is
    dimensionless; Wb/A and T/A are the row units before normalization. The
    colour is a coefficient, not a contribution: the contribution of source
    $j$ is $G_{ij} I_j$, so a pale column carrying a
    large current can still dominate a signal.

    One column (PF2, green) and one row (P3, purple) are outlined in the
    matrix and on the geometry, and the sketches below read them: a column is
    one source seen by every sensor, a row is one sensor seeing every source.
    The forward problem (currents to signals) is a matrix product and unique;
    the inverse problem (14 signals to 40 currents) is not, without
    constraints.

    References
    ----------
    .. [1] W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed.,
           McGraw-Hill (1968), Sec. 7.10 (field of a circular loop).
    .. [2] IMAS Data Dictionary, ``magnetics.b_field_pol_probe[:].poloidal_angle``
           (clockwise from +R), as :func:`vaft.formula.magnetics.probe_axis` states it.
    """
    labels = _check_labels(labels)
    m = response_model()
    items: List = []
    r0, r1, z0, z1 = _VESSEL
    lcfs = distributed_current()["lcfs"]
    # left: sources and sensors
    items.append(Polyline.of(_cm(lcfs), "approx", role="plasma_boundary", closed=True))
    items.append(Polyline.of(_cm([(r0, z0), (r1, z0), (r1, z1), (r0, z1)]), "machine", role="vessel", closed=True))
    for rw, zw in m["sources"]["wall"]:
        items.append(_disc(_cm((rw, zw)), 0.1, "fill=gray!60,draw=none", "wall_element"))
    for rc, zc in m["sources"]["PF"]:
        items.append(_square(_cm((rc, zc)), _S * 0.035, "section fill", "pf_coil"))
    for rf, zf in m["sources"]["plasma"]:
        items.append(_disc(_cm((rf, zf)), 0.08, "fill=islanddark,draw=none", "plasma_filament"))
    for rl, zl in m["loops"]:
        items.append(_square(_cm((rl, zl)), _S * 0.02, "fill=abskinetic,draw=none", "flux_loop"))
    for (rp, zp), angle in zip(m["probes"], m["angles"]):
        c = np.array([math.cos(angle), -math.sin(angle)])                   # +sensitive direction (probe_axis)
        a, b = np.array([rp, zp]) - 0.035 * c, np.array([rp, zp]) + 0.035 * c
        items.append(Arrow(tuple(_cm(a)), tuple(_cm(b)), "vector,driftred,line width=1.8pt", role="probe"))

    # right: the response matrix
    matrix = m["matrix"]
    scaled = matrix / np.max(np.abs(matrix), axis=1, keepdims=True)
    n_rows, n_cols = scaled.shape
    cw, ch = 0.3, 0.5
    xm = _S * (max(c[0] for c in _PF_COILS) + 0.035) + 4.2
    ym = _S * z1 - 0.3
    for i in range(n_rows):
        for j in range(n_cols):
            v = float(scaled[i, j])
            colour = "chartblue" if v >= 0 else "driftred"
            shade = int(round(5 + 85 * abs(v)))
            x0, y0 = xm + j * cw, ym - (i + 1) * ch
            items.append(Polyline.of([(x0, y0), (x0 + cw, y0), (x0 + cw, y0 + ch), (x0, y0 + ch)],
                                     f"fill={colour}!{shade},draw=white,line width=0.3pt",
                                     role=f"response:{i}:{j}", closed=True))
    groups = m["groups"]
    bounds = []
    for g in ("plasma", "PF", "wall"):
        idx = [j for j, x in enumerate(groups) if x == g]
        bounds.append((g, idx[0], idx[-1] + 1))
    for _, a, _ in bounds[1:]:
        x = xm + a * cw
        items.append(Polyline.of([(x, ym + 0.1), (x, ym - n_rows * ch - 0.1)], "lcfs", role="column_group"))
    y_split = ym - m["n_loops"] * ch
    items.append(Polyline.of([(xm - 0.1, y_split), (xm + n_cols * cw + 0.1, y_split)], "lcfs", role="row_group"))
    # the column and the row the illustrations below follow: one PF coil, one probe
    j_hi = groups.index("PF") + _HIGHLIGHT_PF
    i_hi = m["n_loops"] + _HIGHLIGHT_PROBE
    x_j = xm + j_hi * cw
    items.append(Polyline.of([(x_j, ym + 0.06), (x_j + cw, ym + 0.06), (x_j + cw, ym - n_rows * ch - 0.06),
                              (x_j, ym - n_rows * ch - 0.06)], "draw=absfluid,line width=2pt",
                             role="highlight:column", closed=True))
    y_i = ym - (i_hi + 1) * ch
    items.append(Polyline.of([(xm - 0.06, y_i), (xm + n_cols * cw + 0.06, y_i), (xm + n_cols * cw + 0.06, y_i + ch),
                              (xm - 0.06, y_i + ch)], "draw=absequil,line width=2pt",
                             role="highlight:row", closed=True))
    # the same coil and probe on the geometry
    pf = m["sources"]["PF"][_HIGHLIGHT_PF]
    items.append(_square(_cm(pf), _S * 0.035 + 0.12, "draw=absfluid,line width=2pt", "highlight:column"))
    probe = m["probes"][_HIGHLIGHT_PROBE]
    items.append(_disc(_cm(probe), 0.5, "draw=absequil,line width=2pt", "highlight:row", n=40))

    # colour scale: G_ij / max_j |G_ij| from -1 to +1
    y_bar = ym - n_rows * ch - 1.0
    steps = np.linspace(-1.0, 1.0, 9)
    for s, v in enumerate(steps):
        colour = "chartblue" if v >= 0 else "driftred"
        x0 = xm + s * 0.45
        items.append(Polyline.of([(x0, y_bar), (x0 + 0.45, y_bar), (x0 + 0.45, y_bar + 0.35), (x0, y_bar + 0.35)],
                                 f"fill={colour}!{int(round(5 + 85 * abs(v)))},draw=white,line width=0.3pt",
                                 role="colour_scale", closed=True))
    for v, s in ((-1, 0), (0, 4), (1, 8)):
        items.append(Label((xm + (s + 0.5) * 0.45, y_bar - 0.08), f"${v:+d}$" if v else "$0$", _TICK,
                           anchor="north", role="ticks"))

    # the two readings of the matrix, drawn as source -> sensor sketches
    y_s = y_bar - 5.6
    probe_glyph = lambda p, colour="driftred": Arrow((p[0] - 0.28, p[1] - 0.1), (p[0] + 0.28, p[1] + 0.1),
                                                     f"vector,{colour},line width=1.8pt", role="sketch")
    loop_glyph = lambda p: _square(p, 0.17, "fill=abskinetic,draw=none", "sketch")
    # column j: one source, every sensor
    src = np.array([xm + 0.6, y_s])
    items.append(_square(tuple(src), 0.3, "section fill,draw=absfluid,line width=2pt", "sketch:column"))
    sensors = [np.array([xm + 4.2, y_s + dy]) for dy in (1.35, 0.45, -0.45, -1.35)]
    for k, p in enumerate(sensors):
        items.append(loop_glyph(tuple(p)) if k < 2 else probe_glyph(tuple(p)))
        a = src + 0.45 * (p - src) / np.hypot(*(p - src))
        b = p - 0.45 * (p - src) / np.hypot(*(p - src))
        items.append(Arrow(tuple(a), tuple(b), "vector,absfluid,line width=1.2pt", role="sketch:column"))
    # row i: every source, one sensor
    dst = np.array([xm + n_cols * cw - 0.5, y_s])
    srcs = [np.array([xm + 7.6, y_s + dy]) for dy in (1.2, 0.0, -1.2)]
    items.append(_disc(tuple(srcs[0]), 0.13, "fill=islanddark,draw=none", "sketch"))
    items.append(_square(tuple(srcs[1]), 0.22, "section fill", "sketch"))
    items.append(_disc(tuple(srcs[2]), 0.16, "fill=gray!60,draw=none", "sketch"))
    items.append(probe_glyph(tuple(dst)))
    items.append(_disc(tuple(dst), 0.5, "draw=absequil,line width=2pt", "sketch:row", n=40))
    for p in srcs:
        a = p + 0.4 * (dst - p) / np.hypot(*(dst - p))
        b = dst - 0.6 * (dst - p) / np.hypot(*(dst - p))
        items.append(Arrow(tuple(a), tuple(b), "vector,absequil,line width=1.2pt", role="sketch:row"))

    if labels:
        top = _S * z1 + 0.35
        names = {"plasma": "plasma rings, $\\mathbf{G}_p$", "PF": "PF, $\\mathbf{G}_c$",
                 "wall": "wall, $\\mathbf{G}_w$"}
        items += [
            Label((_S * 0.5 * (r0 + r1) + 0.6, top + 1.2), "sources and sensors", _TITLE, anchor="south",
                  role="title"),
            Label((xm + 0.5 * n_cols * cw, top + 1.2), "each sensor sees every source", _TITLE,
                  anchor="south", role="title"),
        ]
        for g, a, b in bounds:
            items.append(Label((xm + 0.5 * (a + b) * cw, ym + 0.65), names[g], _TEXT, anchor="south",
                               role=f"group:{g}"))
        items += [
            Label((x_j + 0.5 * cw, ym + 0.1), "$j$", _TEXT + ",text=absfluid", anchor="south",
                  role="highlight:column"),
            Label((xm + n_cols * cw + 0.15, y_i + 0.5 * ch), "$i$", _TEXT + ",text=absequil", anchor="west",
                  role="highlight:row"),
            Label(tuple(_cm(pf) + np.array([_S * 0.035 + 0.2, 0.0])), "$j$", _TEXT + ",text=absfluid",
                  anchor="west", role="highlight:column"),
            Label((xm - 0.75, ym - 0.5 * m["n_loops"] * ch), "flux loops\\\\ $\\psi$ [Wb/A]",
                  _TEXT + ",align=right", anchor="east", role="rows:flux_loops"),
            Label((xm - 0.75, y_split - 0.5 * m["n_probes"] * ch), "probes\\\\ $B_\\mathrm{probe}$ [T/A]",
                  _TEXT + ",align=right", anchor="east", role="rows:probes"),
        ]
        for i in range(n_rows):
            name = f"L{i + 1}" if i < m["n_loops"] else f"P{i - m['n_loops'] + 1}"
            items.append(Label((xm - 0.12, ym - (i + 0.5) * ch), name, _TICK, anchor="east", role="rows:index"))
        # sensor indices on the geometry
        for i, (rl, zl) in enumerate(m["loops"]):
            inboard = rl < 0.5 * (r0 + r1)
            x = _S * (r0 if inboard else r1) + (-0.12 if inboard else 0.12)
            items.append(Label((x, _S * zl), f"L{i + 1}", _TEXT, anchor="east" if inboard else "west",
                               role="sensor_index"))
        rc_e = _PROBE_ELLIPSE[0]
        for i, (rp, zp) in enumerate(m["probes"]):
            out = np.array([rp - rc_e, zp])
            out /= np.hypot(*out)
            gap = 0.95 if i == _HIGHLIGHT_PROBE else 0.75
            items.append(Label(tuple(_cm((rp, zp)) + gap * out), f"P{i + 1}", _TEXT, anchor="center",
                               role="sensor_index"))
        items.append(Label((_S * _PF_COILS[0][0], _S * (_PF_COILS[0][1] + 0.035) + 0.12), "PF", _TEXT,
                           anchor="south", role="pf_coil"))
        n_src, n_sen = n_cols, n_rows
        items += [
            Label((xm + 9 * 0.45 + 0.3, y_bar + 0.45),
                  "colour: $G_{ij}/\\max_j|G_{ij}|$, dimensionless;\\\\"
                  "before normalization $G_{ij}$ is in the row's units,\\\\Wb/A for flux loops, T/A for probes;\\\\"
                  "sensor $i$ receives $G_{ij}\\,I_j$, so a pale column\\\\with a large current can still dominate",
                  _TEXT + ",align=left", anchor="north west", role="caption"),
            Label((0.5 * (src[0] + sensors[0][0]), y_s + 1.9),
                  "column $j$:\\\\ one source $\\to$ every sensor", _TEXT + ",align=center", anchor="south",
                  role="caption"),
            Label((0.5 * (srcs[0][0] + dst[0]), y_s + 1.9),
                  "row $i$:\\\\ every source $\\to$ one sensor", _TEXT + ",align=center", anchor="south",
                  role="caption"),
            Label((xm + 0.5 * n_cols * cw, y_s - 2.0),
                  "$\\mathbf{s} = \\mathbf{G}_p\\mathbf{I}_p + \\mathbf{G}_c\\mathbf{I}_c"
                  " + \\mathbf{G}_w\\mathbf{I}_w$",
                  _TITLE, anchor="north", role="equation"),
            Label((xm + 0.5 * n_cols * cw, y_s - 3.0),
                  f"forward: given the {n_src} currents, the {n_sen} signals follow uniquely\\\\"
                  f"inverse: {n_sen} signals cannot fix {n_src} currents without constraints",
                  _TEXT + ",align=center", anchor="north", role="caption"),
        ]
        # legend of the geometry
        rows = [
            [(lambda p: _disc(p, 0.08, "fill=islanddark,draw=none", "legend"), "plasma ring"),
             (lambda p: Polyline.of([(p[0] - 0.3, p[1]), (p[0] + 0.3, p[1])], "approx", role="legend"),
              "plasma boundary")],
            [(lambda p: _disc(p, 0.1, "fill=gray!60,draw=none", "legend"), "wall element"),
             (lambda p: _square(p, 0.2, "section fill", "legend"), "PF coil")],
            [(lambda p: _square(p, _S * 0.02, "fill=abskinetic,draw=none", "legend"), "flux loop L"),
             (lambda p: Arrow((p[0] - 0.3, p[1]), (p[0] + 0.3, p[1]), "vector,driftred,line width=1.8pt",
                              role="legend"), "probe P, arrow $= +$")],
        ]
        y_l = _S * z0 - 0.8
        for row in rows:
            for col, (make, text) in enumerate(row):
                x_l = _S * r0 + 0.3 + col * 4.4
                items.append(make((x_l, y_l)))
                items.append(Label((x_l + 0.45, y_l), text, _TEXT, anchor="west", role="legend"))
            y_l -= 0.7
    return Diagram("current_filament_magnetic_response", Scene(tuple(items)),
                   model=copy.deepcopy({"matrix": m["matrix"], "groups": m["groups"],
                                        "plasma_signals": m["plasma_signals"], "n_loops": m["n_loops"],
                                        "n_probes": m["n_probes"]}))


# ---------------------------------------------------------------------------
# filament_singularity_regularization and filament_lattice_phase_error
# ---------------------------------------------------------------------------

#: the ring and its core for the singularity charts [m, m, A]
_RING_R, _CORE_A, _RING_I = 0.4, 0.005, 1.0e5
#: the lattice phase study: spacings (in core radii), the diagonal z offset (in spacings), the observation point
_H_COARSE, _H_FINE, _Z_SHIFT = 1.0 / 3.0, 1.0 / 8.0, 0.37
_OBS_D, _OBS_ANGLE = 1.5, 0.3
#: sub-samples per cell axis for the fractional weights: 32 keeps the total current within 0.04 %
#: (the kernel's default of 5 leaves 0.4 %, which would blur current error with position error)
_FRACTION_SAMPLES = 32
#: the two lattice shifts drawn over the same core, in spacings
_SKETCH_PHASES = (0.0, 0.5)


def _polar_core(nr: int = 40, nt: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.sqrt(np.linspace(0.0, 1.0, nr + 1)) * _CORE_A
    rho = 0.5 * (edges[1:] + edges[:-1])
    rr, tt = np.meshgrid(rho, (np.arange(nt) + 0.5) * 2 * math.pi / nt, indexing="ij")
    return (_RING_R + rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.full(rr.size, _RING_I / rr.size)


def _lattice_weights(h: float, phase: float, fractional: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell centres (R, Z) of a square lattice of spacing ``h`` shifted by ``phase * h``, and each cell's weight.

    Binary: 1 if the cell centre is inside the core, else 0. Fractional: the
    cell's area fraction inside the core, $A_{k,\\mathrm{inside}}/h^2$
    (``fractional_cell_weights_from_boundary`` with :data:`_FRACTION_SAMPLES`
    sub-samples per axis).
    """
    from vaft.process.equilibrium import fractional_cell_weights_from_boundary

    n = int(math.ceil(_CORE_A / h)) + 2
    offs = (np.arange(-n, n + 1) + phase) * h
    r, z = _RING_R + offs, offs + _Z_SHIFT * h                         # diagonal shift, off the symmetry axes
    rm, zm = np.meshgrid(r, z, indexing="ij")
    if fractional:
        t = np.linspace(0.0, 2 * math.pi, 1441)
        w = fractional_cell_weights_from_boundary(r, z, _RING_R + _CORE_A * np.cos(t), _CORE_A * np.sin(t),
                                                  samples_per_axis=_FRACTION_SAMPLES)
    else:
        w = (np.hypot(rm - _RING_R, zm) < _CORE_A).astype(float)
    return rm, zm, w


def _lattice_core(h: float, phase: float, fractional: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A uniform core on a square lattice of spacing ``h`` shifted by ``phase * h``, one ring per cell centre.

    Each ring carries $I_k = J_\\phi h^2 w_k$ with $J_\\phi = I/(\\pi a^2)$; the
    total is not renormalized, so a binary lattice's total current changes
    with its phase.
    """
    rm, zm, w = _lattice_weights(h, phase, fractional)
    keep = w > 0
    current = _RING_I * w[keep] / (math.pi * _CORE_A**2 / h**2)       # J times the cell area inside the core
    return rm[keep], zm[keep], current


@lru_cache(maxsize=None)
def singularity_model() -> dict:
    """The charts' data: field and flux against distance, and the lattice phase errors.

    Distances run straight up from the ring ($R = R_k$, $Z = Z_k + d$), the
    same line for the exact ring, the core and the core sampled as rings;
    the samples sit between the polar lattice's rings and rays. The phase
    errors are the total current against $I$ and the flux at $d = 1.5a$
    against a polar reference of 23,040 rings.
    """
    from vaft.process.equilibrium import filament_flux_and_field

    b_a = MU0 * _RING_I / (2 * math.pi * _CORE_A)
    x = np.linspace(-1.5, 1.0, 241)                                    # log10(d / a)
    d = _CORE_A * 10.0**x
    br, bz = green_br_bz_exact(_RING_R, d, _RING_R, 0.0)
    ring_b = np.hypot(br, bz) * _RING_I / b_a
    ring_psi = green_psi_exact(_RING_R, d, _RING_R, 0.0) / (MU0 * _RING_R)
    core_b, core_a = straight_filament_core_field(d, _RING_I, _CORE_A)
    core_psi = (2 * math.pi * _RING_R * (core_a + MU0 * _RING_I / (2 * math.pi)
                                         * (math.log(8 * _RING_R / _CORE_A) - 2))) / (MU0 * _RING_I * _RING_R)
    rf, zf, cur = _polar_core()
    ds = _CORE_A * np.concatenate([np.sqrt(np.array([1, 3, 6, 10, 15, 21, 28, 35]) / 40.0),
                                   [1.25, 1.6, 2.0, 2.6, 3.4, 4.5, 6.0, 8.0]])
    psi_s, br_s, bz_s = filament_flux_and_field(rf, zf, cur, np.full_like(ds, _RING_R), ds, psi_per_radian=False)
    obs = (_RING_R + _OBS_D * _CORE_A * math.cos(_OBS_ANGLE), _OBS_D * _CORE_A * math.sin(_OBS_ANGLE))
    ref = filament_flux_and_field(*_polar_core(120, 192), *obs, psi_per_radian=False)[0]
    phases = np.linspace(0.0, 1.0, 81)
    errors, current_errors = {}, {}
    for name, h, fractional in (("binary_coarse", _H_COARSE * _CORE_A, False),
                                ("fractional_coarse", _H_COARSE * _CORE_A, True),
                                ("binary_fine", _H_FINE * _CORE_A, False)):
        flux, total = [], []
        for ph in phases:
            lr, lz, li = _lattice_core(h, ph, fractional)
            flux.append(100.0 * (filament_flux_and_field(lr, lz, li, *obs, psi_per_radian=False)[0] / ref - 1.0))
            total.append(100.0 * (li.sum() / _RING_I - 1.0))
        errors[name], current_errors[name] = np.array(flux), np.array(total)
    return {"x": x, "ring_b": ring_b, "core_b": core_b / b_a, "ring_psi": ring_psi, "core_psi": core_psi,
            "xs": np.log10(ds / _CORE_A), "samples_b": np.hypot(br_s, bz_s) / b_a,
            "samples_psi": psi_s / (MU0 * _RING_I * _RING_R), "phases": phases, "errors": errors,
            "current_errors": current_errors, "b_a": b_a, "obs": obs}


def _circle(centre, radius: float, n: int = 97) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n)
    return np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)])


def _into_page(items: List, at, radius: float = 0.2, role: str = "current_into_page") -> None:
    """The +phi current seen in the (R, Z) plane: R right, Z up, so +phi points into the page (a crossed circle)."""
    x, y = float(at[0]), float(at[1])
    items.append(Polyline.of(_circle((x, y), radius, 41), "fill=white,draw=black,line width=0.9pt", role=role,
                             closed=True))
    s = radius * 0.62
    for sx in (1.0, -1.0):
        items.append(Polyline.of([(x - s, y - sx * s), (x + s, y + sx * s)], "draw=black,line width=0.9pt",
                                 role=role))


def _clockwise_b(items: List, centre, radius: float, role: str) -> None:
    """Field arrows on an Amperian loop: clockwise in the (R, Z) plane, around a +phi (into-page) current."""
    for theta in (math.radians(a) for a in (20.0, 110.0, 290.0)):
        p = np.array([centre[0] + radius * math.cos(theta), centre[1] + radius * math.sin(theta)])
        t = np.array([math.sin(theta), -math.cos(theta)])                 # clockwise tangent
        items.append(Arrow(tuple(p - 0.32 * t), tuple(p + 0.32 * t), "field vector", role=role))


def _ampere_sketches(items: List, y_c: float, labels: bool) -> None:
    """Three mechanism sketches above the charts: the ring as a straight wire, the ideal filament, the core."""
    # the ring, and the patch near it that is locally a straight wire
    cx, rx, ry = 2.6, 2.3, 0.8
    t = np.linspace(0.0, 2.0 * math.pi, 181)
    ring = np.column_stack([cx + rx * np.cos(t), y_c + ry * np.sin(t)])
    front = ring[:, 1] <= y_c
    items += split(ring, front, "current ring,line width=1.6pt", "current ring back", "sketch:ring")
    items.append(Arrow((cx + 0.15, y_c - ry), (cx + 0.6, y_c - ry + 0.012), "vector,driftred!80!black",
                       role="sketch:ring"))
    items.append(Arrow((cx, y_c), (cx - rx, y_c), "width arrow", role="sketch:ring", both=True))
    t_zoom = -0.55                                                        # a front-right patch of the ring
    zoom = (cx + rx * math.cos(t_zoom), y_c + ry * math.sin(t_zoom))
    items.append(Polyline.of(_circle(zoom, 0.42), "draw=black,line width=0.9pt", role="sketch:zoom", closed=True))
    items.append(Arrow((zoom[0] + 0.5, zoom[1]), (9.4 - 1.65, y_c - 0.2), "connector", role="sketch:zoom"))
    # the ideal filament and the uniform core, both with an Amperian loop of radius d
    ideal, core = (9.4, y_c), (16.6, y_c)
    a_cm, d_ideal, d_core = 1.75, 1.25, 1.1
    items.append(Polyline.of(_circle(core, a_cm), "fill=qblue!22,draw=qblue!70!black,line width=0.9pt",
                             role="sketch:core", closed=True))
    items.append(Polyline.of(_circle(core, d_core), "fill=qblue!55,draw=none", role="sketch:enclosed",
                             closed=True))
    for c, d in ((ideal, d_ideal), (core, d_core)):
        items.append(Polyline.of(_circle(c, d), "approx,line width=1.0pt", role="sketch:loop", closed=True))
        _clockwise_b(items, c, d, "sketch:field")
        _into_page(items, c, 0.17 if c == ideal else 0.22)
        ang_d = math.radians(225.0)
        items.append(Arrow((c[0] + 0.25 * math.cos(ang_d), c[1] + 0.25 * math.sin(ang_d)),
                           (c[0] + d * math.cos(ang_d), c[1] + d * math.sin(ang_d)), "leader",
                           role="sketch:d"))
    ang = math.radians(160.0)
    items.append(Arrow((core[0] + 0.25 * math.cos(ang), core[1] + 0.25 * math.sin(ang)),
                       (core[0] + a_cm * math.cos(ang), core[1] + a_cm * math.sin(ang)), "leader",
                       role="sketch:a"))
    if not labels:
        return
    items += [
        Label((cx - 0.5 * rx, y_c + 0.12), "$R$", _TEXT, anchor="south", role="sketch:ring"),
        Label((zoom[0], zoom[1] - 0.5), "near the ring, $d \\ll R$:\\\\ a straight wire",
              _TEXT + ",align=center", anchor="north", role="sketch:zoom"),
        Label((ideal[0], y_c + 2.2), "ideal filament (radius 0)", _TITLE, anchor="south", role="sketch:title"),
        Label((core[0], y_c + 2.2), "uniform core, radius $a$", _TITLE, anchor="south", role="sketch:title"),
        Label((ideal[0] - 0.32, y_c - 0.62), "$d$", _TEXT, anchor="north west", role="sketch:d"),
        Label((core[0] - 0.3, y_c - 0.55), "$d$", _TEXT, anchor="north west", role="sketch:d"),
        Label((core[0] - 0.95, y_c + 0.5), "$a$", _TEXT, anchor="south", role="sketch:a"),
        Label((0.5 * (zoom[0] + 0.5 + ideal[0] - 1.65), 0.5 * (zoom[1] + y_c - 0.2) + 0.08), "its cross-section",
              "small label,text=black!70", anchor="south", role="sketch:zoom"),
        Label((ideal[0], y_c - 1.65), "$I_\\mathrm{enc} = I$ for every $d$\\\\ $\\Rightarrow B \\propto 1/d$",
              _TEXT + ",align=center", anchor="north", role="sketch:ideal"),
        Label((core[0], y_c - 2.05), "$I_\\mathrm{enc} = I\\,(d/a)^2$ for $d < a$\\\\ $\\Rightarrow B \\propto d$",
              _TEXT + ",align=center", anchor="north", role="sketch:core"),
        Label((0.5 * (ideal[0] + core[0]), y_c + 3.05),
              "Amp\\`ere's law on a loop of radius $d$: $B(d) = \\mu_0 I_\\mathrm{enc}(d)/(2\\pi d)$", _TITLE,
              anchor="south", role="sketch:ampere"),
        Label((core[0] + a_cm + 0.25, y_c + 0.9), "current $+\\phi$\\\\ into the page,\\\\ $B$ clockwise",
              "small label,align=left,text=black!70", anchor="west", role="sketch:direction"),
    ]


def filament_singularity_regularization(*, labels: bool = True) -> Diagram:
    r"""An ideal ring is singular on itself; a finite core of radius $a$ is not -- Ampere's law shows why.

    The one message: on a loop of radius $d$ around a zero-radius filament the
    enclosed current is always $I$, so $B = \mu_0 I/(2\pi d)$ grows without
    bound as $d \to 0$; inside a uniform core only $I(d/a)^2$ is enclosed, so
    $B$ falls linearly to zero and the flux stays finite.

    Top, the mechanism. Near a ring of radius $R$ ($d \ll R$) the ring is
    locally a straight wire. In its cross-section (R right, Z up) a $+\phi$
    current points into the page and $B$ circles it clockwise. Ampere's law on
    a loop of radius $d$ gives $B(d) = \mu_0 I_\mathrm{enc}(d)/(2\pi d)$, with
    $I_\mathrm{enc} = I$ for the ideal filament and $I(d/a)^2$ inside a uniform
    core of radius $a$.

    Bottom, the consequence, for $R = 0.4$ m and $a = 5$ mm ($R/a = 80$),
    every $d$ measured straight up from the ring. Solid: the exact toroidal
    ring (``green_br_bz_exact``, ``green_psi_exact``). Dashed: the straight
    uniform core (``straight_filament_core_field``), a local approximation for
    $d \ll R$, embedded in the ring for the flux. Red dots: the same core as
    2,560 exact rings, which follow the core. (a) $|B|$ in units of
    $B_a = \mu_0 I/(2\pi a)$: $1/d$ for the ring, $\propto d$ inside the core.
    (b) The flux $\psi$ in Wb (total through the circle at height $d$, not per
    radian), scaled by $\mu_0IR$: $\ln(1/d)$ for the ring, finite for the core.
    This is why a ring Green function cannot be evaluated at its own source,
    and why a self-inductance needs a finite core:
    $L = \mu_0R(\ln(8R/a) - 7/4)$.

    References
    ----------
    .. [1] J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999),
           Sec. 5.3 (field of a straight current, Ampere's law).
    .. [2] W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed.,
           McGraw-Hill (1968), Sec. 8.10 (self-inductance of a circular ring,
           $\mu_0 R(\ln(8R/a) - 7/4)$).
    """
    labels = _check_labels(labels)
    m = singularity_model()
    items: List = []
    gap = 3.6
    x_ticks, x_text = [-1.0, 0.0, 1.0], ["$0.1$", "$1$", "$10$"]
    styles = {"surface": "mesh hidden", "ring": "boundary", "core": "approx"}
    _ampere_sketches(items, CHART_HEIGHT + 5.9, labels)
    # (a) field, linear in |B|
    ca = Chart(x_range=(-1.5, 1.0), y_range=(0.0, 2.5))
    ca.curves["ring"] = np.stack([m["x"], m["ring_b"]], -1)
    ca.curves["core"] = np.stack([m["x"], m["core_b"]], -1)
    ca.curves["surface"] = np.array([[0.0, 0.0], [0.0, 2.5]])
    items += _chart_items(render_chart(ca, x_label="$d/a$", y_label="$|B|/B_a$", curve_styles=styles,
                                       region_text={}, x_ticks=x_ticks, y_ticks=[0.0, 1.0, 2.0],
                                       x_tick_text=x_text))
    for xv, yv in zip(m["xs"], m["samples_b"]):
        items.append(_disc(ca.to_cm((xv, yv)), 0.07, "fill=driftred,draw=none", "lattice_samples"))
    # (b) flux
    xb = CHART_WIDTH + gap
    top_b = math.ceil(float(np.max(m["core_psi"])) + 1.5)
    cb = Chart(x_range=(-1.5, 1.0), y_range=(0.0, float(top_b)))
    cb.curves["ring"] = np.stack([m["x"], m["ring_psi"]], -1)
    cb.curves["core"] = np.stack([m["x"], m["core_psi"]], -1)
    cb.curves["surface"] = np.array([[0.0, 0.0], [0.0, float(top_b)]])
    scene_b = render_chart(cb, x_label="$d/a$", y_label="$\\psi/(\\mu_0 I R)$", curve_styles=styles,
                           region_text={}, x_ticks=x_ticks, y_ticks=[float(v) for v in range(0, top_b + 1, 2)],
                           x_tick_text=x_text)
    items += _chart_items(scene_b, (xb, 0.0))
    for xv, yv in zip(m["xs"], m["samples_psi"]):
        p = cb.to_cm((xv, yv))
        items.append(_disc((float(p[0]) + xb, float(p[1])), 0.07, "fill=driftred,draw=none", "lattice_samples"))
    if labels:
        title_y = CHART_HEIGHT + 1.0
        items += [
            Label((0.5 * CHART_WIDTH, title_y), "(a) field", _TITLE, anchor="south", role="title"),
            Label((xb + 0.5 * CHART_WIDTH, title_y), "(b) flux", _TITLE, anchor="south", role="title"),
        ]
        items += [Label(tuple(ca.to_cm((-0.52, 2.2))), "ideal ring:\\\\ $B \\propto 1/d$", _TEXT + ",align=right",
                        anchor="east", role="curve:ring"),
                  Label(tuple(ca.to_cm((-1.45, 0.42))), "uniform core:\\\\ $B \\propto d$ inside",
                        _TEXT + ",align=left", anchor="south west", role="curve:core"),
                  Label(tuple(ca.to_cm((0.05, 2.35))), "$d = a$", _TEXT, anchor="west", role="core_surface"),
                  Label(tuple(ca.to_cm((0.35, 1.45))), "red dots: the core\\\\ as 2,560 rings",
                        _TEXT + ",align=left", anchor="west", role="lattice_samples")]
        pr = cb.to_cm((-1.0, float(np.interp(-1.0, m["x"], m["ring_psi"]))))
        pc = cb.to_cm((-1.45, float(m["core_psi"][0])))
        ps = cb.to_cm((0.05, float(top_b) * 0.93))
        items += [Label((float(pr[0]) + xb + 0.15, float(pr[1]) + 0.1), "ideal ring: $\\propto \\ln(1/d)$, unbounded",
                        _TEXT, anchor="south west", role="curve:ring"),
                  Label((float(pc[0]) + xb, float(pc[1]) - 0.25), "uniform core: finite", _TEXT,
                        anchor="north west", role="curve:core"),
                  Label((float(ps[0]) + xb, float(ps[1])), "$d = a$", _TEXT, anchor="west", role="core_surface")]
        items.append(Label((0.5 * (xb + CHART_WIDTH), -1.75),
                           "solid: the exact toroidal ring; dashed: a straight core, a local approximation"
                           " for $d \\ll R$ ($R = 0.4$ m, $a = 5$ mm)"
                           "\\\\ $B_a = \\mu_0 I/(2\\pi a)$; $\\psi$ in Wb (total, not per radian); $d$ straight up"
                           " from the ring"
                           "\\\\ so a Green function cannot be evaluated at its own source, and a self-inductance"
                           " needs the core: $L = \\mu_0 R(\\ln(8R/a) - 7/4)$",
                           _TEXT + ",align=center", anchor="north", role="caption"))
    return Diagram("filament_singularity_regularization", Scene(tuple(items)),
                   model=copy.deepcopy({"x": m["x"], "ring_b": m["ring_b"], "core_b": m["core_b"],
                                        "ring_psi": m["ring_psi"], "core_psi": m["core_psi"],
                                        "samples_b": m["samples_b"], "samples_psi": m["samples_psi"],
                                        "xs": m["xs"]}))


def _lattice_sketch(items: List, x0: float, y0: float, phase: float, size: float) -> None:
    """The fixed core (a circle) under a binary lattice at ``phase``, centred at (x0, y0); cells shaded by weight."""
    h = _H_COARSE * _CORE_A
    rm, zm, w = _lattice_weights(h, phase, False)
    scale = size / (2.0 * _CORE_A)                                      # cm per m: the core spans ``size``
    half = 0.5 * scale * h
    lim = 0.5 * size + scale * h
    for rc, zc, wc in zip(rm.ravel(), zm.ravel(), w.ravel()):
        x, y = x0 + scale * (rc - _RING_R), y0 + scale * zc
        if abs(x - x0) > lim or abs(y - y0) > lim:
            continue
        style = (f"fill=qblue!{int(round(70 * wc))},draw=black!25,line width=0.3pt" if wc > 0
                 else "fill=white,draw=black!25,line width=0.3pt")
        items.append(Polyline.of([(x - half, y - half), (x + half, y - half), (x + half, y + half),
                                  (x - half, y + half)], style, role="lattice_cell", closed=True))
        items.append(_disc((x, y), 0.045, "fill=black!55,draw=none", "cell_centre"))
    items.append(Polyline.of(_circle((x0, y0), 0.5 * size, 121), "lcfs,line width=1.3pt", role="core", closed=True))


def _boundary_cell() -> dict:
    """A real boundary cell of the coarse lattice at shift 0: centre inside, about 70 % of its area inside."""
    h = _H_COARSE * _CORE_A
    rm, zm, wf = _lattice_weights(h, _SKETCH_PHASES[0], True)
    _, _, wb = _lattice_weights(h, _SKETCH_PHASES[0], False)
    candidates = np.flatnonzero((wb.ravel() == 1.0) & (wf.ravel() > 0.5) & (wf.ravel() < 0.85))
    k = int(candidates[np.argmin(np.abs(wf.ravel()[candidates] - 0.7))])
    return {"r": float(rm.ravel()[k]), "z": float(zm.ravel()[k]), "fraction": float(wf.ravel()[k]), "h": h}


def _clip_box(polygon: np.ndarray, r_lo: float, r_hi: float, z_lo: float, z_hi: float) -> np.ndarray:
    """``polygon`` clipped to the box, by clipping R, then Z through swapped coordinates."""
    piece = _clip_strip(polygon, r_lo, r_hi)
    if len(piece) < 3:
        return np.zeros((0, 2))
    return _clip_strip(piece[:, ::-1], z_lo, z_hi)[:, ::-1]


def filament_lattice_phase_error(*, labels: bool = True) -> Diagram:
    r"""Fractional cell weights suppress, but do not remove, the lattice-phase error.

    The one message: when a fixed current boundary is represented on a lattice
    of rings, the result depends on where the lattice happens to fall (its
    phase). Counting each cell by its area inside the boundary keeps the total
    current, which suppresses most of the error; what remains comes from the
    rings sitting at cell centres, so positions and higher moments still change
    with the shift.

    Left, the mechanism: the same core of radius $a$ (fixed) under a lattice of
    spacing $h = a/3$ at two shifts -- only the grid moves, and binary weights
    (a cell counts whole if its centre is inside) take in different cells.
    Below, one real boundary cell magnified: binary gives $w_k = 1$, fractional
    gives $w_k = A_{k,\mathrm{inside}}/h^2$; every ring carries
    $I_k = J_\phi h^2 w_k$ with $J_\phi = I/(\pi a^2)$, not renormalized.
    Fractional weights come from ``fractional_cell_weights_from_boundary``
    with 32 x 32 sub-samples per cell. Right, the consequence, against the
    lattice shift $s$ (diagonal: the lattice moves by $s$ along both $+R$ and
    $+Z$, in spacings): the total-current error and the
    error of the total flux $\psi$ (Wb) at $d = 1.5a$ outside the core
    against a polar reference of 23,040 rings. The ring and core are those of
    ``filament_singularity_regularization`` ($R = 0.4$ m, $a = 5$ mm).

    References
    ----------
    .. [1] W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed.,
           McGraw-Hill (1968), Sec. 7.10 (field of a circular loop).
    .. [2] Issue #2468, current filament methods (VEST-Tokamak/vaft).
    """
    labels = _check_labels(labels)
    m = singularity_model()
    items: List = []
    # left: two lattice shifts over the same core
    size = 3.2
    k_s = 0.72                                                            # chart scale
    ch_h = k_s * CHART_HEIGHT
    y_top = 2 * ch_h + 1.6                                                # top of the upper chart
    y_s = y_top - 0.5 * size - 0.4
    xs = (0.5 * size + 0.9, 1.5 * size + 3.0)
    for x0, ph in zip(xs, _SKETCH_PHASES):
        _lattice_sketch(items, x0, y_s, ph, size)
    # the magnified boundary cell
    cell = _boundary_cell()
    zs = 2.3                                                              # cm per cell
    sc = zs / cell["h"]
    x_z, y_z = xs[0] - 0.6, y_s - 0.5 * size - 3.5                        # centre of the magnified cell
    half = 0.5 * zs
    t = np.linspace(0.0, 2.0 * math.pi, 721)
    disc = np.column_stack([x_z + sc * (_RING_R + _CORE_A * np.cos(t) - cell["r"]),
                            y_z + sc * (_CORE_A * np.sin(t) - cell["z"])])
    inside = _clip_box(disc, x_z - half, x_z + half, y_z - half, y_z + half)
    items.append(Polyline.of([(x_z - half, y_z - half), (x_z + half, y_z - half), (x_z + half, y_z + half),
                              (x_z - half, y_z + half)], "fill=white,draw=black!60,line width=0.8pt",
                             role="boundary_cell", closed=True))
    if len(inside) >= 3:
        items.append(Polyline.of(inside, "fill=qblue!55,draw=none", role="boundary_cell_inside", closed=True))
    arc = disc[(np.abs(disc[:, 0] - x_z) <= half + 0.35) & (np.abs(disc[:, 1] - y_z) <= half + 0.35)]
    items.append(Polyline.of(arc, "lcfs,line width=1.3pt", role="boundary_cell_edge"))
    items.append(_disc((x_z, y_z), 0.09, "fill=black!70,draw=none", "boundary_cell_centre"))
    # right: total-current error and flux error against the shift
    styles = {"binary_coarse": "boundary", "fractional_coarse": "orbit electron,driftred,line width=1.6pt",
              "binary_fine": "approx"}
    xc = xs[1] + 0.5 * size + 3.4
    charts = []
    for key, y_off, y_label in (("current_errors", ch_h + 1.6, "$I$ error [\\%]"),
                                ("errors", 0.0, "$\\psi$ error [\\%]")):
        span = max(float(np.max(np.abs(v))) for v in m[key].values())
        top = 5.0 * math.ceil(span * 1.1 / 5.0)
        c = Chart(x_range=(0.0, 1.0), y_range=(-top, top))
        for name in styles:
            c.curves[name] = np.stack([m["phases"], m[key][name]], -1)
        c.curves["zero"] = np.array([[0.0, 0.0], [1.0, 0.0]])
        scene = render_chart(c, x_label="lattice shift $s/h$" if key == "errors" else "", y_label=y_label,
                             curve_styles={"zero": "mesh hidden", **styles}, region_text={},
                             x_ticks=[0.0, 0.5, 1.0], y_ticks=[-top, 0.0, top])
        items += _chart_items(scene.transformed(scale=k_s), (xc, y_off))
        charts.append((c, y_off))
    if labels:
        items += [
            Label((0.5 * (xs[0] + xs[1]), y_top + 0.5),
                  "the same core; only the grid moves,\\\\by $s$ along both $+R$ and $+Z$",
                  _TITLE + ",align=center", anchor="south", role="title"),
            Label((xs[0], y_s - 0.5 * size - 0.7), "shift $s = 0$", _TEXT, anchor="north", role="caption:shift"),
            Label((xs[1], y_s - 0.5 * size - 0.7), "shift $s = h/2$", _TEXT, anchor="north",
                  role="caption:shift"),
            Label((x_z + half + 0.4, y_z + 0.2),
                  f"binary: centre inside, $w_k = 1$\\\\ fractional: $w_k = A_{{k,\\mathrm{{inside}}}}/h^2"
                  f" = {cell['fraction']:.2f}$\\\\ ring current $I_k = J_\\phi h^2 w_k$",
                  _TEXT + ",align=left", anchor="west", role="caption:weights"),
            Label((x_z, y_z + half + 0.15), "one boundary cell", _TEXT, anchor="south", role="caption:cell"),
            Label((xc + 0.5 * k_s * CHART_WIDTH, y_top + 0.5), "fractional weights suppress the phase error",
                  _TITLE, anchor="south", role="title"),
        ]
        leg = [("binary_coarse", "binary, $h = a/3$"), ("fractional_coarse", "fractional, $h = a/3$"),
               ("binary_fine", "binary, $h = a/8$")]
        for i, (name, text) in enumerate(leg):
            y = y_top - 0.4 - 0.65 * i
            x_l = xc + k_s * CHART_WIDTH + 0.6
            items += [Polyline.of([(x_l, y), (x_l + 0.8, y)], styles[name], role=f"legend:{name}"),
                      Label((x_l + 0.95, y), text, _TEXT, anchor="west", role=f"legend:{name}")]
        residual = {name: float(np.max(np.abs(m["errors"][name] - m["current_errors"][name])))
                    for name in ("binary_coarse", "fractional_coarse")}
        items.append(Label((xc + k_s * CHART_WIDTH + 0.6, 0.5 * ch_h),
                           "most of the $\\psi$ error\\\\ is the $I$ error; the rest\\\\ comes from ring positions\\\\"
                           f" and higher moments:\\\\ binary $\\le {residual['binary_coarse']:.1f}$\\,\\%,"
                           f"\\\\ fractional $\\le {residual['fractional_coarse']:.2f}$\\,\\%",
                           _TEXT + ",align=left", anchor="west", role="caption:residual"))
        items.append(Label((xc + 0.5 * k_s * CHART_WIDTH, -1.6),
                           "$\\psi$ at $d = 1.5a$ against 23,040 rings; $I_k$ not renormalized",
                           _TEXT, anchor="north", role="caption"))
    return Diagram("filament_lattice_phase_error", Scene(tuple(items)),
                   model=copy.deepcopy({"errors": m["errors"], "current_errors": m["current_errors"],
                                        "phases": m["phases"], "boundary_cell": cell}))


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = ("toroidal_current_filament", "current_filament_magnetic_response", "filament_singularity_regularization",
           "filament_lattice_phase_error")

#: The committed reference SVGs this module's builders draw: asset file name -> (builder, keyword arguments).
CANONICAL_ASSETS = {f"{name}.svg": (name, {}) for name in EXPORTS}
