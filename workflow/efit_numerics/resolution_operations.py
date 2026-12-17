"""Compare coordinate, field, and tracing operations on the same VEST states."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from qualify_resolution import SMOKE_TIMES, write_report
from vaft.data.eqdsk import ods_psi_to_wb_per_radian_factor
from vaft.formula.constants import MU0
from vaft.omas import load
from vaft.process.equilibrium import (
    as_equilibrium,
    compare_contours,
    grad_shafranov_operator,
    make_equilibrium_field_interpolator,
    straight_field_line_map,
    trace_field_line,
)

LEVELS = (0.3, 0.5, 0.7, 0.9)
SHEAR_RADII = (0.3, 0.5, 0.7)


def case_at(ods, time):
    for index, row in ods["equilibrium.time_slice"].items():
        if "time" in row and round(row["time"] * 1000) == time:
            return index, row
    raise ValueError(f"equilibrium time {time} ms is unavailable")


def evaluate(ods, time, points=None):
    index, row = case_at(ods, time)
    eq = as_equilibrium(ods, time_index=index)
    mapping = straight_field_line_map(
        eq.psi, eq.r, eq.z, eq.psi_axis, eq.psi_boundary, eq.magnetic_axis,
        n_theta=64, n_surfaces=32,
    )
    surfaces = {str(level): mapping.surface(level, n_theta=64) for level in LEVELS}
    if points is None:
        middle = surfaces["0.5"]
        selected = [0, 8, 16, 32]
        points = np.column_stack((middle["r"][selected], middle["z"][selected]))
    field = make_equilibrium_field_interpolator(eq)
    B = [field(r, z) for r, z in points]
    r, z = points.T
    factor = ods_psi_to_wb_per_radian_factor(ods, index)
    current = np.abs(grad_shafranov_operator(eq.psi * factor, eq.r, eq.z)) / (MU0 * eq.r[:, None])
    current_at = RegularGridInterpolator((eq.r, eq.z), current, bounds_error=False)(points)

    start_r, start_z = points[1]
    trace = trace_field_line(
        start_r, start_z, 0.0, field, max_length_m=10.0,
        r_bounds=(eq.r[0], eq.r[-1]), z_bounds=(eq.z[0], eq.z[-1]),
    )

    psi = np.asarray(eq.psi_1d)
    psin = (psi - psi[0]) / (psi[-1] - psi[0])
    q = np.asarray(eq.q)
    near = (psin > 0.02) & (psin <= 0.05) & np.isfinite(q)
    axis_deviation = float(q[0] - np.polyfit(psin[near], q[near], 1)[1]) if near.sum() >= 2 else None
    xpoints = []
    if "boundary.x_point" in row:
        xpoints = [
            [float(x["r"]), float(x["z"])] for x in row["boundary.x_point"].values()
            if "r" in x and "z" in x
        ]
        xpoints.sort(key=lambda point: (point[1], point[0]))
    values = {
        "psi_norm": mapping.psi_norm(r, z),
        "theta_star_rad": mapping.theta_star(r, z),
        "field_T": B,
        "j_tor_abs_A_m2": current_at,
        "trace": {
            "end_rz": [float(trace["R"][-1]), float(trace["Z"][-1])],
            "end_phi_rad": float(trace["phi"][-1]),
            "length_m": float(trace["arc_length_m"][-1]),
            "termination": trace["termination_reason"],
        },
        "q_axis": float(q[0]),
        "q_axis_minus_extrapolation": axis_deviation,
        "x_points": xpoints,
    }
    if "profiles_1d.rho_tor_norm" in row:
        rho = np.asarray(row["profiles_1d.rho_tor_norm"])
        if rho.shape == q.shape and np.all(np.diff(rho) > 0) and np.all(q != 0):
            shear = (rho / q) * np.gradient(q, rho)
            values["shear"] = np.interp(SHEAR_RADII, rho, shear)
    return points, surfaces, values


def compare_operations(reference, candidate, time):
    try:
        points, a_shapes, a = evaluate(reference, time)
        _, b_shapes, b = evaluate(candidate, time, points)
    except (KeyError, TypeError, ValueError) as error:
        return {"status": "unassessed", "reason": str(error)}

    paired = {}
    for name in ("psi_norm", "theta_star_rad", "field_T", "j_tor_abs_A_m2", "shear"):
        if name not in a or name not in b:
            continue
        difference = np.asarray(b[name]) - np.asarray(a[name])
        if name == "theta_star_rad":
            difference = np.angle(np.exp(1j * difference))
        finite = np.abs(difference[np.isfinite(difference)])
        if finite.size:
            paired[name] = {"samples": int(finite.size), "max_abs_delta": float(finite.max())}
    surfaces = {}
    for level, left in a_shapes.items():
        right = b_shapes[level]
        shift = compare_contours(left["r"], left["z"], right["r"], right["z"])
        surfaces[level] = {
            "contour_rms_mm": float(1000 * shift["rms"]),
            "line_integral": [float(2 * np.pi * np.mean(s["weight"])) for s in (left, right)],
        }
    xpoints = [a["x_points"], b["x_points"]]
    displacement = None
    if xpoints[0] and len(xpoints[0]) == len(xpoints[1]):
        displacement = (1000 * np.linalg.norm(np.subtract(*xpoints), axis=1)).tolist()
    return {
        "status": "paired", "probe_rz_m": points.tolist(), "differences": paired,
        "surfaces": surfaces, "trace": [a["trace"], b["trace"]],
        "trace_end_displacement_mm": float(1000 * np.linalg.norm(np.subtract(a["trace"]["end_rz"], b["trace"]["end_rz"]))),
        "q_axis": [a["q_axis"], b["q_axis"]],
        "q_axis_minus_extrapolation": [a["q_axis_minus_extrapolation"], b["q_axis_minus_extrapolation"]],
        "x_points_m": xpoints, "x_point_displacements_mm": displacement,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {}
    for shot, times in SMOKE_TIMES.items():
        baseline = load(args.root / f"full/{shot}/129x129/equilibrium.h5")
        report[str(shot)] = groups = {}
        for label, branch in (("65x129", "full"), ("65x65", "full"), ("b01", "box/b01/full"), ("b02", "box/b02/full")):
            grid = label if label.startswith("65") else "129x129"
            candidate = load(args.root / f"{branch}/{shot}/{grid}/equilibrium.h5")
            groups[label] = {str(t): compare_operations(baseline, candidate, t) for t in times}
    write_report(args.output, report)
