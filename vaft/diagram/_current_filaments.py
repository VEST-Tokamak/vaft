"""Current filament methods, part 1: the equivalent ring, its magnetic response and its singularity (#2468).

``toroidal_current_filament``
    a toroidal current filament is a coaxial ring; a continuous $J_\\phi(R, Z)$
    is lumped into such rings, keeping the total current and the centroid,
    which is not the magnetic axis;
``current_filament_magnetic_response``
    every sensor reads a linear superposition of ring Green functions over the
    plasma filaments, the PF coils and the passive wall: one response matrix,
    drawn from the computed kernels;
``filament_singularity_regularization``
    the ideal ring's field diverges as $1/d$ and its flux logarithmically; a
    finite uniform core removes both, and a lattice of filaments carries a
    grid-phase error that fractional cell weights reduce.

The distributed truth is the analytic limited Solov'ev equilibrium of
``vaft.process.equilibrium.solovev_example``; the rings, coils and sensors
are a machine-independent toy around it.  Every number drawn comes from
``vaft.process.equilibrium.filament_flux_and_field`` (full weber,
``psi_per_radian=False``), ``discrete_current_moments`` and
``vaft.formula.green.straight_filament_core_field``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

from vaft.formula.constants import MU0
from vaft.formula.green import green_br_bz_exact, green_psi_exact, straight_filament_core_field
from vaft.formula.magnetics import project_poloidal_field

from ._chart import CHART_HEIGHT, CHART_WIDTH, Chart, render_chart
from ._projection import camera, project, split
from ._render import Diagram
from ._scene import Arrow, Label, Marker, Polyline, Scene

#: drawing scale of the (R, Z) panels [cm per m]
_S = 9.0
#: 3-D view scale [cm per m]
_S3 = 9.5
#: lumping lattice of ``toroidal_current_filament``: (columns in R, rows in Z)
_LUMP = (4, 6)
#: citations are quiet grey superscripts
_CITE = "black!50"
#: the toy machine of ``current_filament_magnetic_response`` [m]
_VESSEL = (0.10, 0.75, -0.62, 0.62)
_PF_COILS = ((0.86, 0.50), (0.86, 0.18), (0.86, -0.18), (0.86, -0.50))
_WALL_PER_SIDE = 3
#: flux loops just inside the vessel, and probes (position, DD poloidal_angle) on a ring inside them
_FLUX_LOOPS = ((0.13, 0.40), (0.13, 0.0), (0.13, -0.40), (0.72, 0.40), (0.72, 0.0), (0.72, -0.40))
_N_PROBES = 8


def _check_labels(labels) -> bool:
    if not isinstance(labels, bool):
        raise ValueError(f"labels must be True or False, not {labels!r}")
    return labels


def _cite(*numbers: int) -> str:
    return "\\textsuperscript{\\textcolor{" + _CITE + "}{" + ",".join(map(str, numbers)) + "}}"


def _notes(items: List, x0: float, x1: float, y_top: float, notes, *, columns: int, role: str = "notes") -> None:
    """Numbered notes below the figure as columns of text, numbers matching the superscripts."""
    width = (x1 - x0) / columns
    lines = [f"\\parbox[t]{{{width - 0.4:.2f}cm}}{{\\raggedright\\hangindent=1.1em\\hangafter=1\\noindent"
             + _cite(i) + "\\," + text + "\\strut}"
             for i, text in enumerate(notes, start=1)]
    per = -(-len(lines) // columns)
    for c in range(columns):
        chunk = lines[c * per:(c + 1) * per]
        if chunk:
            items.append(Label((x0 + c * width, y_top), "\\par ".join(chunk),
                               f"note,align=left,font=\\small,text width={width - 0.4:.2f}cm",
                               anchor="north west", role=f"{role}:{c}"))


def _lines(r: np.ndarray, z: np.ndarray, field: np.ndarray, level: float) -> List[np.ndarray]:
    """Contour lines of ``field`` (indexed (R, Z)) at ``level``, as (R, Z) points [m]."""
    from contourpy import LineType, contour_generator

    gen = contour_generator(x=r, y=z, z=field.T, line_type=LineType.Separate)
    return [np.round(np.asarray(line), 9) for line in gen.lines(level) if len(line) > 2]


def _cm(pts, offset=(0.0, 0.0), scale: float = _S) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return np.stack([offset[0] + scale * pts[..., 0], offset[1] + scale * pts[..., 1]], -1)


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


def _inside(polygon: np.ndarray, pts: np.ndarray) -> np.ndarray:
    from matplotlib.path import Path

    return Path(polygon).contains_points(pts)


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
    r_edges = np.linspace(lcfs[:, 0].min(), lcfs[:, 0].max(), columns + 1)
    z_edges = np.linspace(lcfs[:, 1].min(), lcfs[:, 1].max(), rows + 1)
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
# toroidal_current_filament
# ---------------------------------------------------------------------------


def _ring(radius: float, height: float, n: int = 241) -> np.ndarray:
    p = np.linspace(0.0, 2.0 * math.pi, n)
    return np.stack([radius * np.cos(p), radius * np.sin(p), np.full_like(p, height)], -1)


def toroidal_current_filament(*, labels: bool = True) -> Diagram:
    r"""A toroidal current filament is a coaxial ring; a continuous $J_\phi$ is lumped into such rings.

    (a) One filament in 3-D: a ring of radius $R_k$ at height $Z_k$ about the
    symmetry axis, carrying $I_k$ in $+\phi$, inside the plasma torus (the
    LCFS revolved, thin lines). (b) The continuous toroidal current density
    of the limited Solov'ev equilibrium, shaded inside its LCFS; for this
    family it varies with $R$ only. (c) The same current lumped into rings, one
    per cell of a coarse lattice at that cell's current centroid:
    ``discrete_current_moments`` of the rings gives the distributed total
    current and centroid exactly (cross), which is not the magnetic axis
    (dot). The red ring is the one drawn in (a).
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
    items += split(project(ring, _S3), ring[:, :2] @ view[:2] > 0, "current ring,line width=1.6pt",
                   "current ring back", "filament_ring")
    p0 = az + 0.35                                                         # +phi on the front of the ring
    tip = np.array([rk * math.cos(p0), rk * math.sin(p0), zk])
    tangent = np.array([-math.sin(p0), math.cos(p0), 0.0])
    items.append(Arrow(tuple(project(tip - 0.07 * tangent, _S3)), tuple(project(tip + 0.07 * tangent, _S3)),
                       "vector,driftred!80!black", role="filament_current"))
    axis_lo, axis_hi = project(np.array([0.0, 0.0, -0.5]), _S3), project(np.array([0.0, 0.0, 0.56]), _S3)
    items.append(Arrow(tuple(axis_lo), tuple(axis_hi), "frame axis arrow", role="symmetry_axis"))
    ph_r = az + 0.5 * math.pi                                              # the right-hand meridian
    centre = project(np.array([0.0, 0.0, zk]), _S3)
    on_ring = project(np.array([rk * math.cos(ph_r), rk * math.sin(ph_r), zk]), _S3)
    items.append(Arrow(tuple(centre), tuple(on_ring), "width arrow", role="filament_radius", both=True))
    items.append(Marker(tuple(on_ring), "o", "diagnostic point", role="filament_section"))

    # (b) and (c): R-Z panels
    x_b = 0.62 * _S3 + 2.6 - _S * lcfs[:, 0].min()
    x_c = x_b + _S * (lcfs[:, 0].max() - lcfs[:, 0].min()) + 3.6
    j_all = np.abs(truth["j_all"][:, truth["z"].size // 2])
    strips = np.linspace(lcfs[:, 0].min(), lcfs[:, 0].max(), 25)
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
    for i, (r, z) in enumerate(zip(fil["r"], fil["z"])):
        items.append(Marker(tuple(_cm((r, z), (x_c, 0.0))), "o", "diagnostic point" if i == k else "grid node",
                            role="filament"))
    moments = fil["lumped"]
    for x0 in (x_b, x_c):
        items.append(Marker(tuple(_cm(truth["axis"], (x0, 0.0))), "o", "opoint", role="magnetic_axis"))
        items.append(Marker(tuple(_cm((moments.centroid_r, moments.centroid_z), (x0, 0.0))), "x", "xpoint",
                            role="current_centroid"))
    x_gap0 = x_b + _S * lcfs[:, 0].max() + 0.4
    x_gap1 = x_c + _S * lcfs[:, 0].min() - 0.4
    items.append(Arrow((x_gap0, 0.0), (x_gap1, 0.0), "connector", role="lumping"))
    top = _S * float(lcfs[:, 1].max()) + 0.5

    if labels:
        items += [
            Label((0.0, top + 0.9), "(a) one filament: a coaxial ring", "label", anchor="south", role="title"),
            Label((x_b + _S * 0.4, top + 0.9), "(b) continuous $J_\\phi(R, Z)$", "label", anchor="south",
                  role="title"),
            Label((x_c + _S * 0.4, top + 0.9), "(c) equivalent rings" + _cite(1), "label", anchor="south",
                  role="title"),
            Label(tuple(axis_hi + np.array([0.18, -0.15])), "$Z$", "label", anchor="west", role="symmetry_axis"),
            Label(tuple(0.5 * (centre + on_ring) + np.array([0.0, 0.1])), "$R_k$", "label", anchor="south",
                  role="filament_radius"),
            Label(tuple(on_ring + np.array([0.2, 0.0])), "$(R_k, Z_k)$", "small label", anchor="west",
                  role="filament_section"),
            Label(tuple(project(tip + 0.08 * tangent, _S3) + np.array([0.1, -0.1])), "$I_k$", "label",
                  anchor="north west", role="filament_current"),
            Label((0.5 * (x_gap0 + x_gap1), 0.15), "lump", "small label", anchor="south", role="lumping"),
            Label((x_b + _S * 0.4, -top + 0.2), "Solov'ev: $J_\\phi$ varies with $R$ only", "small label",
                  anchor="north", role="current_density"),
            Label((x_c + _S * 0.4, -top + 0.2), f"{fil['r'].size} rings, same $I_p$" + _cite(2), "small label",
                  anchor="north", role="ring_count"),
        ]
        legend_y = -top - 0.75
        items += [
            Marker((x_b + 0.0, legend_y), "o", "opoint", role="legend"),
            Label((x_b + 0.25, legend_y), "magnetic axis", "small label", anchor="west", role="legend"),
            Marker((x_b + 3.6, legend_y), "x", "xpoint", role="legend"),
            Label((x_b + 3.85, legend_y), "current centroid" + _cite(3), "small label", anchor="west",
                  role="legend"),
            Marker((x_c + 1.6, legend_y), "o", "diagnostic point", role="legend"),
            Label((x_c + 1.85, legend_y), "the ring of (a)", "small label", anchor="west", role="legend"),
        ]
        offset = 1e3 * math.hypot(moments.centroid_r - truth["axis"][0], moments.centroid_z - truth["axis"][1])
        _notes(items, -0.62 * _S3, x_c + _S * 0.75, legend_y - 0.6, (
            "Each ring takes its lattice cell's current at that cell's current centroid, so $I_p$ and the "
            "centroid are kept exactly; the second moments shrink by the variance inside each cell.",
            "A representation, not a measured profile: ring currents and positions are not $J_\\phi$, "
            "pressure or $q$.",
            "The centroid is a moment of $J_\\phi$, the axis the extremum of $\\psi$; here they are "
            f"{offset:.0f}\\,mm apart, the current weighted to the inboard side.",
            "Ring flux and field: Jackson (1999) \\S 5.5; Smythe (1968) \\S 7.10.",
        ), columns=2)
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


def _probes() -> Tuple[np.ndarray, np.ndarray]:
    """Probe positions on an ellipse inside the flux loops, oriented tangentially (DD clockwise angle)."""
    t = (np.arange(_N_PROBES) + 0.5) * 2.0 * math.pi / _N_PROBES
    rc, ar, az = 0.425, 0.25, 0.53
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
    # the flux map of the rings alone, on a grid that avoids the rings
    r = np.linspace(_VESSEL[0], _VESSEL[1], 66) + 0.0013
    z = np.linspace(_VESSEL[2], _VESSEL[3], 125) + 0.0011
    rr, zz = np.meshgrid(r, z, indexing="ij")
    psi_map, _, _ = filament_flux_and_field(fil["r"], fil["z"], fil["current"], rr, zz, psi_per_radian=False)
    return {"sources": sources, "groups": tuple(groups), "loops": loops, "probes": probes, "angles": angles,
            "matrix": matrix, "plasma_signals": plasma, "grid": (r, z), "psi": psi_map,
            "n_loops": len(loops), "n_probes": len(probes)}


def current_filament_magnetic_response(*, labels: bool = True) -> Diagram:
    r"""Each sensor reads a linear superposition of ring Green functions: one response matrix.

    Left: the equivalent plasma rings of ``toroidal_current_filament``, four
    PF coils, a passive wall cut into ring elements, flux loops (squares) and
    poloidal-field probes (ticks along their sensitive axis), over the flux of
    the plasma rings alone. Right: the computed response of every sensor
    (rows) to a unit current in every source (columns), each row scaled by its
    largest entry, blue positive and red negative. With all source currents in
    one vector the signals are this matrix times it, so the plasma part is
    found only after the PF and wall columns are accounted for.
    """
    labels = _check_labels(labels)
    m = response_model()
    items: List = []
    r0, r1, z0, z1 = _VESSEL
    # left: geometry over the plasma rings' flux
    r, z = m["grid"]
    lcfs = distributed_current()["lcfs"]
    rr, zz = np.meshgrid(r, z, indexing="ij")
    outside = ~_inside(lcfs, np.stack([rr.ravel(), zz.ravel()], -1)).reshape(rr.shape)
    psi = m["psi"]
    lo, hi = np.percentile(psi[outside], [5.0, 99.0])
    for level in np.linspace(lo, hi, 11):
        for line in _lines(r, z, psi, level):
            keep = ~_inside(lcfs, line)
            runs = np.split(line, np.flatnonzero(np.diff(keep.astype(int))) + 1)
            for run in runs:
                if len(run) > 2 and not _inside(lcfs, run[len(run) // 2:len(run) // 2 + 1])[0]:
                    items.append(Polyline.of(_cm(run), "surface", role="plasma_flux"))
    items.append(Polyline.of(_cm(lcfs), "approx", role="plasma_boundary", closed=True))
    items.append(Polyline.of(_cm([(r0, z0), (r1, z0), (r1, z1), (r0, z1)]), "machine", role="vessel", closed=True))
    for rw, zw in m["sources"]["wall"]:
        items.append(Marker(tuple(_cm((rw, zw))), "o", "fill=gray!60", role="wall_element"))
    h = 0.035
    for rc, zc in m["sources"]["PF"]:
        items.append(Polyline.of(_cm([(rc - h, zc - h), (rc + h, zc - h), (rc + h, zc + h), (rc - h, zc + h)]),
                                 "section fill", role="pf_coil", closed=True))
    for rf, zf in m["sources"]["plasma"]:
        items.append(Marker(tuple(_cm((rf, zf))), "o", "grid node", role="plasma_filament"))
    s = 0.018
    for rl, zl in m["loops"]:
        items.append(Polyline.of(_cm([(rl - s, zl - s), (rl + s, zl - s), (rl + s, zl + s), (rl - s, zl + s)]),
                                 "fill=abskinetic,draw=none", role="flux_loop", closed=True))
    for (rp, zp), angle in zip(m["probes"], m["angles"]):
        c = np.array([math.cos(angle), -math.sin(angle)])
        a, b = np.array([rp, zp]) - 0.03 * c, np.array([rp, zp]) + 0.03 * c
        items.append(Polyline.of(_cm([a, b]), "vector,-,driftred,line width=2.2pt", role="probe"))

    # right: the response matrix
    matrix = m["matrix"]
    scaled = matrix / np.max(np.abs(matrix), axis=1, keepdims=True)
    n_rows, n_cols = scaled.shape
    cell = 0.42
    xm = _S * (max(c[0] for c in _PF_COILS) + 0.035) + 3.6
    ym = _S * z1 - 0.2
    for i in range(n_rows):
        for j in range(n_cols):
            v = float(scaled[i, j])
            colour = "chartblue" if v >= 0 else "driftred"
            shade = int(round(5 + 85 * abs(v)))
            x0, y0 = xm + j * cell, ym - (i + 1) * cell
            items.append(Polyline.of([(x0, y0), (x0 + cell, y0), (x0 + cell, y0 + cell), (x0, y0 + cell)],
                                     f"fill={colour}!{shade},draw=white,line width=0.3pt",
                                     role=f"response:{i}:{j}", closed=True))
    groups = m["groups"]
    bounds = []
    for g in ("plasma", "PF", "wall"):
        idx = [j for j, x in enumerate(groups) if x == g]
        bounds.append((g, idx[0], idx[-1] + 1))
    for _, a, _ in bounds[1:]:
        x = xm + a * cell
        items.append(Polyline.of([(x, ym + 0.1), (x, ym - n_rows * cell - 0.1)], "lcfs", role="column_group"))
    y_split = ym - m["n_loops"] * cell
    items.append(Polyline.of([(xm - 0.1, y_split), (xm + n_cols * cell + 0.1, y_split)], "lcfs", role="row_group"))
    if labels:
        top = _S * z1 + 0.35
        names = {"plasma": "plasma rings", "PF": "PF", "wall": "passive wall"}
        items += [
            Label((_S * 0.5 * (r0 + r1), top + 0.6), "sources and sensors" + _cite(1), "label", anchor="south",
                  role="title"),
            Label((xm + 0.5 * n_cols * cell, top + 0.6), "unit-current response, row-scaled" + _cite(2), "label",
                  anchor="south", role="title"),
        ]
        for g, a, b in bounds:
            items.append(Label((xm + 0.5 * (a + b) * cell, ym + 0.15), names[g], "small label", anchor="south",
                               role=f"group:{g}"))
        items += [
            Label((xm - 0.2, ym - 0.5 * m["n_loops"] * cell), "flux loops\\\\ $\\psi$ [Wb]",
                  "small label,align=right", anchor="east", role="rows:flux_loops"),
            Label((xm - 0.2, y_split - 0.5 * m["n_probes"] * cell), "probes" + _cite(3) + "\\\\ $B_\\mathrm{probe}$ [T]",
                  "small label,align=right", anchor="east", role="rows:probes"),
            Label((_S * (_PF_COILS[0][0] + 0.05), _S * (_PF_COILS[0][1] + 0.05)), "PF", "small label",
                  anchor="south west", role="pf_coil"),
            Label((_S * r0, _S * z0 - 0.15), "vessel, cut into wall elements (grey); squares: flux loops; "
                  "ticks: probes" + _cite(4), "small label", anchor="north west", role="vessel"),
        ]
        legend_y = ym - n_rows * cell - 0.6
        items += [Polyline.of([(xm, legend_y), (xm + cell, legend_y), (xm + cell, legend_y + cell),
                               (xm, legend_y + cell)], "fill=chartblue!90,draw=none", role="legend", closed=True),
                  Label((xm + cell + 0.12, legend_y + 0.5 * cell), "$+$", "small label", anchor="west", role="legend"),
                  Polyline.of([(xm + 1.6, legend_y), (xm + 1.6 + cell, legend_y), (xm + 1.6 + cell, legend_y + cell),
                               (xm + 1.6, legend_y + cell)], "fill=driftred!90,draw=none", role="legend",
                              closed=True),
                  Label((xm + 1.6 + cell + 0.12, legend_y + 0.5 * cell), "$-$", "small label", anchor="west",
                        role="legend")]
        _notes(items, _S * r0, xm + n_cols * cell, _S * z0 - 1.1, (
            "Every source is an axisymmetric ring: the plasma rings, each PF coil and each passive wall element "
            "enter through the same ring Green function, full weber.",
            "Column $j$: the signals of a unit current in source $j$ alone. Sensors read the sum over all "
            "columns, so plasma, PF and wall currents must be separated before the plasma columns are fitted.",
            "A probe reads $(B_R, B_Z)$ projected on its sensitive axis, the DD clockwise angle.",
            "Contours: flux of the plasma rings alone, outside the plasma (dashed); the measured flux adds the "
            "PF and wall terms.",
        ), columns=2)
    return Diagram("current_filament_magnetic_response", Scene(tuple(items)),
                   model={"matrix": m["matrix"], "groups": m["groups"], "plasma_signals": m["plasma_signals"],
                          "n_loops": m["n_loops"], "n_probes": m["n_probes"]})


# ---------------------------------------------------------------------------
# filament_singularity_regularization
# ---------------------------------------------------------------------------

#: the ring and its core for the singularity charts [m, m, A]
_RING_R, _CORE_A, _RING_I = 0.4, 0.005, 1.0e5


def _polar_core(nr: int = 40, nt: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.sqrt(np.linspace(0.0, 1.0, nr + 1)) * _CORE_A
    rho = 0.5 * (edges[1:] + edges[:-1])
    rr, tt = np.meshgrid(rho, (np.arange(nt) + 0.5) * 2 * math.pi / nt, indexing="ij")
    return (_RING_R + rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.full(rr.size, _RING_I / rr.size)


def _lattice_core(h: float, phase: float, fractional: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A uniform core on a square lattice of spacing ``h`` shifted by ``phase * h``, one ring per cell."""
    from vaft.process.equilibrium import fractional_cell_weights_from_boundary

    n = int(math.ceil(_CORE_A / h)) + 2
    offs = (np.arange(-n, n + 1) + phase) * h
    r, z = _RING_R + offs, offs + 0.37 * h                             # diagonal shift, off the symmetry axes
    rm, zm = np.meshgrid(r, z, indexing="ij")
    if fractional:
        t = np.linspace(0.0, 2 * math.pi, 1441)
        w = fractional_cell_weights_from_boundary(r, z, _RING_R + _CORE_A * np.cos(t), _CORE_A * np.sin(t))
    else:
        w = (np.hypot(rm - _RING_R, zm) < _CORE_A).astype(float)
    keep = w > 0
    current = _RING_I * w[keep] / (math.pi * _CORE_A**2 / h**2)       # J times the cell area inside the core
    return rm[keep], zm[keep], current


@lru_cache(maxsize=None)
def singularity_model() -> dict:
    """The three charts' data: field and flux against distance, and the lattice phase error.

    Distances run straight up from the ring ($R = R_k$, $Z = Z_k + d$), the
    same line for the exact ring, the core and the core sampled as rings;
    the samples sit between the polar lattice's rings and rays.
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
    obs = (_RING_R + 1.5 * _CORE_A * math.cos(0.3), 1.5 * _CORE_A * math.sin(0.3))
    ref = filament_flux_and_field(*_polar_core(120, 192), *obs, psi_per_radian=False)[0]
    phases = np.linspace(0.0, 1.0, 81)
    errors = {}
    for name, h, fractional in (("binary_coarse", _CORE_A / 3, False), ("fractional_coarse", _CORE_A / 3, True),
                                ("binary_fine", _CORE_A / 8, False)):
        errors[name] = np.array([
            100.0 * (filament_flux_and_field(*_lattice_core(h, ph, fractional), *obs, psi_per_radian=False)[0]
                     / ref - 1.0) for ph in phases])
    return {"x": x, "ring_b": ring_b, "core_b": core_b / b_a, "ring_psi": ring_psi, "core_psi": core_psi,
            "xs": np.log10(ds / _CORE_A), "samples_b": np.hypot(br_s, bz_s) / b_a,
            "samples_psi": psi_s / (MU0 * _RING_I * _RING_R), "phases": phases, "errors": errors, "b_a": b_a}


def filament_singularity_regularization(*, labels: bool = True) -> Diagram:
    r"""The ideal ring is singular on itself; a finite core is not, and a lattice of rings depends on its phase.

    (a) $|B|$ straight above a ring of radius $R$, against the distance $d$ in
    units of a core radius $a$: the exact ring (solid) grows as $1/d$ without
    bound; a uniform core of radius $a$ (``straight_filament_core_field``,
    dashed) is linear inside and joins it at $d = a$; the same core as 2560
    rings (dots) follows the core, not the ring. (b) The flux, scaled by
    $\mu_0IR$: logarithmic for the ring, finite for the core embedded in the
    ring. (c) A core on a square lattice of rings: the flux error at
    $d = 1.5a$ as the lattice slides by one spacing $h$, for cells counted
    whole (binary) or by their area inside the core (fractional).
    """
    labels = _check_labels(labels)
    m = singularity_model()
    items: List = []
    gap = 3.4
    x_ticks, x_text = [-1.0, 0.0, 1.0], ["$0.1$", "$1$", "$10$"]
    # (a) field, linear in |B|
    ca = Chart(x_range=(-1.5, 1.0), y_range=(0.0, 2.5))
    ca.curves["ring"] = np.stack([m["x"], m["ring_b"]], -1)
    ca.curves["core"] = np.stack([m["x"], m["core_b"]], -1)
    ca.curves["surface"] = np.array([[0.0, 0.0], [0.0, 2.5]])
    items += list(render_chart(ca, x_label="$d/a$", y_label="$|B|/B_a$",
                               curve_styles={"surface": "mesh hidden", "ring": "boundary", "core": "approx"},
                               region_text={}, x_ticks=x_ticks, y_ticks=[0.0, 1.0, 2.0], x_tick_text=x_text).items)
    for xv, yv in zip(m["xs"], m["samples_b"]):
        items.append(Marker(tuple(ca.to_cm((xv, yv))), "o", "diagnostic point", role="lattice_samples"))
    # (b) flux
    xb = CHART_WIDTH + gap
    top_b = math.ceil(float(np.max(m["core_psi"])) + 1.5)
    cb = Chart(x_range=(-1.5, 1.0), y_range=(0.0, float(top_b)))
    cb.curves["ring"] = np.stack([m["x"], m["ring_psi"]], -1)
    cb.curves["core"] = np.stack([m["x"], m["core_psi"]], -1)
    cb.curves["surface"] = np.array([[0.0, 0.0], [0.0, float(top_b)]])
    scene_b = render_chart(cb, x_label="$d/a$", y_label="$\\psi/(\\mu_0 I R)$",
                           curve_styles={"surface": "mesh hidden", "ring": "boundary", "core": "approx"},
                           region_text={}, x_ticks=x_ticks, y_ticks=[float(v) for v in range(0, top_b + 1, 2)],
                           x_tick_text=x_text)
    items += list(scene_b.transformed(offset=(xb, 0.0)).items)
    for xv, yv in zip(m["xs"], m["samples_psi"]):
        p = cb.to_cm((xv, yv))
        items.append(Marker((float(p[0]) + xb, float(p[1])), "o", "diagnostic point", role="lattice_samples"))
    # (c) lattice phase
    xc = 2 * (CHART_WIDTH + gap)
    span = max(float(np.max(np.abs(v))) for v in m["errors"].values())
    top_c = 5.0 * math.ceil(span * 1.1 / 5.0)
    cc = Chart(x_range=(0.0, 1.0), y_range=(-top_c, top_c))
    styles = {"binary_coarse": "boundary", "fractional_coarse": "orbit electron,driftred,line width=1.3pt",
              "binary_fine": "approx"}
    for name in styles:
        cc.curves[name] = np.stack([m["phases"], m["errors"][name]], -1)
    cc.curves["zero"] = np.array([[0.0, 0.0], [1.0, 0.0]])
    items += list(render_chart(cc, x_label="lattice shift$/h$", y_label="flux error [\\%]",
                               curve_styles={"zero": "mesh hidden", **styles}, region_text={},
                               x_ticks=[0.0, 0.5, 1.0], y_ticks=[-top_c, 0.0, top_c]).transformed(offset=(xc, 0.0)).items)
    if labels:
        title_y = CHART_HEIGHT + 1.0
        items += [
            Label((0.5 * CHART_WIDTH, title_y), "(a) field near the ring" + _cite(1, 4), "label", anchor="south",
                  role="title"),
            Label((xb + 0.5 * CHART_WIDTH, title_y), "(b) flux near the ring" + _cite(2), "label", anchor="south",
                  role="title"),
            Label((xc + 0.5 * CHART_WIDTH, title_y), "(c) lattice phase error" + _cite(3), "label", anchor="south",
                  role="title"),
        ]
        items += [Label(tuple(ca.to_cm((-0.52, 2.2))), "ideal ring", "small label", anchor="east",
                        role="curve:ring"),
                  Label(tuple(ca.to_cm((-1.45, 0.45))), "uniform core", "small label", anchor="west",
                        role="curve:core"),
                  Label(tuple(ca.to_cm((0.05, 2.35))), "$d = a$", "small label", anchor="west", role="core_surface"),
                  Label(tuple(ca.to_cm((0.35, 1.9))), "dots: the core\\\\ as 2560 rings", "small label,align=left",
                        anchor="north west", role="lattice_samples")]
        pr = cb.to_cm((-1.0, float(np.interp(-1.0, m["x"], m["ring_psi"]))))
        pc = cb.to_cm((-1.2, float(m["core_psi"][0])))
        items += [Label((float(pr[0]) + xb + 0.15, float(pr[1]) + 0.1), "ring: $\\ln(1/d)$", "small label",
                        anchor="south west", role="curve:ring"),
                  Label((float(pc[0]) + xb, float(pc[1]) - 0.2), "core: finite on its axis", "small label",
                        anchor="north west", role="curve:core")]
        leg = [("binary_coarse", "binary, $h = a/3$"), ("fractional_coarse", "fractional, $h = a/3$"),
               ("binary_fine", "binary, $h = a/8$")]
        for i, (name, text) in enumerate(leg):
            y = CHART_HEIGHT - 0.35 - 0.55 * i
            items += [Polyline.of([(xc + CHART_WIDTH + 0.5, y), (xc + CHART_WIDTH + 1.3, y)], styles[name],
                                  role=f"legend:{name}"),
                      Label((xc + CHART_WIDTH + 1.45, y), text, "small label", anchor="west", role=f"legend:{name}")]
        _notes(items, -1.0, xc + CHART_WIDTH + 4.6, -2.3, (
            "$B_a = \\mu_0 I/(2\\pi a)$. Within $d \\ll R$ the ring's field is that of a line current "
            "(Jackson 1999, \\S 5.3); a uniform core of radius $a$ is linear inside and identical outside. "
            "Inside the core the rings add the ring's own $O(a/R)$ toroidal field.",
            "Ring flux $\\to \\mu_0 IR(\\ln(8R/d) - 2)$ for $d \\ll R$; the embedded core is finite on its axis, "
            "and its current-weighted mean is the ring self-inductance $\\mu_0R(\\ln(8R/a) - 7/4)$ "
            "(Smythe 1968, \\S 8.10).",
            "Lattice of rings at cell centres, shifted diagonally; binary counts a cell whole if its centre is "
            "inside, fractional by its area inside (\\texttt{fractional\\_cell\\_weights\\_from\\_boundary}). "
            "Reference: the core as 23\\,040 rings.",
            f"$R = {_RING_R:g}$\\,m, $a = {1000 * _CORE_A:g}$\\,mm, all distances straight up from the ring: a local "
            "picture, not the toroidal solution; corrections are $O(d/R)$.",
        ), columns=2)
    return Diagram("filament_singularity_regularization", Scene(tuple(items)),
                   model={"errors": m["errors"], "phases": m["phases"], "x": m["x"], "ring_b": m["ring_b"],
                          "core_b": m["core_b"], "ring_psi": m["ring_psi"], "core_psi": m["core_psi"],
                          "samples_b": m["samples_b"], "samples_psi": m["samples_psi"], "xs": m["xs"]})


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = ("toroidal_current_filament", "current_filament_magnetic_response", "filament_singularity_regularization")

#: The committed reference SVGs this module's builders draw: asset file name -> (builder, keyword arguments).
CANONICAL_ASSETS = {f"{name}.svg": (name, {}) for name in EXPORTS}
