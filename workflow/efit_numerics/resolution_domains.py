"""Enumerate and rank the #2596 domain search before running any EFUND jobs."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from domain_grid import ROUTINE_DOMAIN
from qualify_resolution import ERA, GRIDS
from vaft.machine_mapping.efund_geometry import efund_geometry_from_static
from vaft.omas.vest_upstream import VEST_MACHINE_ERAS, build_static_ods
from vaft.process.equilibrium import fractional_cell_weights_from_boundary

PROPOSED_DOMAIN = (0.01, 1.10, -1.30, 1.30)
MIN_CLEARANCE_M = 0.0005


def domain_candidates(grid, limiter, search_points):
    r, z = (np.asarray(axis) for axis in limiter)
    if r.size != z.size or r.size < 3:
        raise ValueError("limiter outline must have at least three R/Z points")
    closed_r = np.r_[r, r[0]]
    closed_z = np.r_[z, z[0]]
    vertical = closed_r[:-1][(np.diff(closed_r) == 0) & (np.diff(closed_z) != 0)]
    horizontal = closed_z[:-1][(np.diff(closed_z) == 0) & (np.diff(closed_r) != 0)]
    if not vertical.size or not horizontal.size:
        raise ValueError("expected axis-aligned limiter faces in both directions")
    bounds = [
        np.linspace(routine, proposed, 3)
        for routine, proposed in zip(ROUTINE_DOMAIN, PROPOSED_DOMAIN)
    ]
    points = np.asarray(search_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not points.size or not np.isfinite(points).all():
        raise ValueError("provide finite reference axis and separatrix positions in metres")

    rows = []
    for box in product(*bounds):
        r_min, r_max, z_min, z_max = box
        radial = np.linspace(r_min, r_max, grid[0])
        vertical_grid = np.linspace(z_min, z_max, grid[1])
        dr, dz = radial[1] - radial[0], vertical_grid[1] - vertical_grid[0]
        clearance = float(min(
            np.min(np.abs(radial[:, None] - vertical)),
            np.min(np.abs(vertical_grid[:, None] - horizontal)),
        ))
        margin = float(min(
            ((points[:, 0] - r_min) / dr).min(), ((r_max - points[:, 0]) / dr).min(),
            ((points[:, 1] - z_min) / dz).min(), ((z_max - points[:, 1]) / dz).min(),
        ))
        rejected = []
        if not (0 < r_min < r.min() <= r.max() < r_max and z_min < z.min() <= z.max() < z_max):
            rejected.append("limiter_or_axis_outside_domain")
        if clearance < MIN_CLEARANCE_M:
            rejected.append("limiter_face_clearance")
        if margin <= 2:
            rejected.append("reference_axis_or_separatrix_within_two_cells")
        weights = fractional_cell_weights_from_boundary(radial, vertical_grid, r, z)
        rows.append({
            "box": list(box), "area_m2": (r_max - r_min) * (z_max - z_min),
            "cell_sizes_m": [dr, dz], "cell_aspect": max(dr / dz, dz / dr),
            "limiter_clearance_mm": 1e3 * clearance, "search_margin_cells": margin,
            "limiter_mask_cells": int(np.count_nonzero(weights > 0.5)),
            "limiter_mask_area_m2": float(np.count_nonzero(weights > 0.5) * dr * dz),
            "geometric_rejections": rejected,
        })
    return sorted(rows, key=lambda row: (bool(row["geometric_rejections"]), row["area_m2"], row["cell_aspect"]))


def era_geometry():
    def bounds(r, z, width=0, height=0):
        return [
            float((r - width / 2).min()), float((r + width / 2).max()),
            float((z - height / 2).min()), float((z + height / 2).max()),
        ]

    eras = {}
    for era in VEST_MACHINE_ERAS:
        ods, manifest = build_static_ods(era.name)
        g = efund_geometry_from_static(ods, manifest=manifest)
        outline = ods["wall.description_2d.0.limiter.unit.0.outline"]
        pf67 = {
            row["name"]: row for row in g.group_summary()
            if row["name"].startswith(("PF6", "PF7"))
        }
        eras[era.name] = {
            "pf_windings": bounds(g.fcoil_r, g.fcoil_z, g.fcoil_w, g.fcoil_h),
            "passive_centers": bounds(g.vessel_r, g.vessel_z),
            "limiter": bounds(outline["r"], outline["z"]),
            "flux_loops": bounds(g.loop_r, g.loop_z),
            "probes": bounds(g.probe_r, g.probe_z),
            "pf67": pf67,
        }
    return eras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", choices=GRIDS)
    parser.add_argument("search_points", type=Path, help="JSON array of reference axis and separatrix R/Z pairs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ods, _ = build_static_ods(ERA)
    outline = ods["wall.description_2d.0.limiter.unit.0.outline"]
    rows = domain_candidates(
        GRIDS[args.grid], (outline["r"], outline["z"]), json.loads(args.search_points.read_text()),
    )
    args.output.write_text(json.dumps({"eras": era_geometry(), "candidates": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
