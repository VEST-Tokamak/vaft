"""Compare full-discharge trajectories at identical physical times for #468."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from omas import load_omas_json

from qualify_468 import BOXES, write_report
from vaft.omas import load
from vaft.process.equilibrium import compare_contours
from vaft.validation.equilibrium_regime import classify_equilibrium_regimes


def number(x):
    return isinstance(x, (int, float)) and np.isfinite(x)


def summarize_finite(values):
    valid = [v for v in values if number(v)]
    return {"count": len(valid), "median": float(np.median(valid)), "max": max(valid)} if valid else {"count": 0}


def summarize(report, phases, validation):
    rows = [{**row, "phase": phases.get(row["time_us"])} for row in report["rows"]]
    times = [row["time_us"] for row in rows if row.get("usable")]
    diagnostic = {
        key: summarize_finite([row.get("scalars", {}).get(key) for row in rows if row.get("usable")])
        for key in ("chisq", "terror", "condno")
    }
    diagnostic["final_log_residual"] = summarize_finite([row.get("final_residual") for row in rows])
    return {
        "solver_fit_on_usable": diagnostic,
        "diagnostic_families": {
            name: {
                "statuses": value["counts"],
                "normalized_rms": summarize_finite([row.get("z_rms") for row in value["slices"]]),
                "reduced_chi2": summarize_finite([row.get("chi_squared_reduced") for row in value["slices"]]),
            }
            for name, value in validation.get("diagnostic_fit", {}).items()
            if "slices" in value
        },
        "requested": len(rows), "usable": len(times), "vacuum": len(report["vacuum"]),
        "gaps_us_between_usable": list(map(int, np.diff(times))),
        "flags": dict(Counter(str(row.get("jflag", "missing")) for row in rows)),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "termination": dict(Counter(str(row.get("exit_path") or "unassigned") for row in rows)),
        "iterations": dict(Counter(str(row.get("iterations", "unassigned")) for row in rows)),
        "phases": {
            str(phase): dict(Counter(row["status"] for row in rows if row["phase"] == phase))
            for phase in sorted({row["phase"] for row in rows}, key=str)
        },
        "seconds": report["seconds"], "file_bytes": report["storage"]["bytes"],
    }


def paired_geometry(left, right, times):
    def rows(path):
        ods = load(path / "equilibrium.h5")
        return {round(row["time"] * 1e6): row for row in ods["equilibrium.time_slice"].values()}
    a, b = rows(left), rows(right)
    results = {}
    for t in times:
        x, y = a[t], b[t]
        r = {}
        outline = ("boundary.outline.r", "boundary.outline.z")
        if all(p in row for row in (x, y) for p in outline):
            try:
                distances = compare_contours(*(row[p] for row in (x, y) for p in outline))
                r["lcfs_rms_mm"] = 1000 * distances["rms"]
            except ValueError as error:
                r["contour_issue"] = str(error)
        if "profiles_1d.psi" in x and "profiles_1d.psi" in y:
            flux = np.linspace(0.05, 1.0, 96)
            for field in ("q", "pressure", "f", "f_df_dpsi"):
                key = f"profiles_1d.{field}"
                if key not in x or key not in y:
                    continue
                p = []
                for row in (x, y):
                    psi = row["profiles_1d.psi"]
                    if psi[-1] == psi[0]:
                        break
                    p.append(np.interp(flux, (psi - psi[0]) / (psi[-1] - psi[0]), row[key]))
                if len(p) == 2:
                    delta = np.abs(p[1] - p[0])
                    valid = delta[np.isfinite(delta)]
                    if valid.size:
                        r[f"{field}_max_abs"] = float(valid.max())
            if "profiles_1d.q" in x and "profiles_1d.q" in y:
                r["native_q0"] = [float(x["profiles_1d.q"][0]), float(y["profiles_1d.q"][0])]
        results[t] = r
    return results


def compare(left, right):
    reports = [json.loads((p / "report.json").read_text()) for p in (left, right)]
    a, b = [{row["time_us"]: row for row in r["rows"]} for r in reports]
    if any(len(index) != len(report["rows"]) for index, report in zip((a, b), reports)):
        raise ValueError("duplicate requested time in cadence report")
    for key in ("shot", "window_half_s", "efit_binary_sha256"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"cadence reports disagree on {key}")
    common = sorted(a.keys() & b.keys())
    if reports[0]["scientific_sha256"] != reports[1]["scientific_sha256"]:
        raise ValueError("the scientific configurations differ")
    if a.keys() - b.keys():
        raise ValueError("a requested reference time is absent from the comparison clock")
    if reports[0]["box"] == reports[1]["box"] and reports[0]["table_identity"] != reports[1]["table_identity"]:
        raise ValueError("a cadence pair switched EFUND tables")
    paired = [t for t in common if a[t].get("usable") and b[t].get("usable")]
    scalar_deltas = {}
    for t in paired:
        x, y = a[t].get("scalars", {}), b[t].get("scalars", {})
        scalar_deltas[t] = {
            k: (y[k] - x[k]) * (10 if k in {"rm", "zm", "aminor"} else 1)
            for k in x.keys() & y.keys() if number(x[k]) and number(y[k])
        }
    interpolation = {}
    for t, row in b.items():
        low = t // 1000 * 1000
        if t in a or not row.get("usable") or not all(a.get(tick, {}).get("usable") for tick in (low, low + 1000)):
            continue
        lhs, rhs = (a[tick].get("scalars", {}) for tick in (low, low + 1000))
        actual = row.get("scalars", {})
        fraction = (t - low) / 1000
        interpolation[t] = {
            k: (actual[k] - (lhs[k] + fraction * (rhs[k] - lhs[k]))) * (10 if k in {"rm", "zm", "aminor"} else 1)
            for k in lhs.keys() & rhs.keys() & actual.keys() if all(number(d[k]) for d in (lhs, rhs, actual))
        }
    return {
        "between_usable_1ms_endpoints_minus_linear_interpolation": interpolation,
        "common_requested": len(common), "paired_usable": len(paired),
        "lost_usable_us": [t for t in common if a[t].get("usable") and not b[t].get("usable")],
        "gained_usable_us": [t for t in common if b[t].get("usable") and not a[t].get("usable")],
        "additional": dict(Counter(row["status"] for t, row in b.items() if t not in a)),
        "scalar_deltas": scalar_deltas, "geometry_profiles": paired_geometry(left, right, paired),
    }


def main(root):
    out = {}
    for shot in (39916, 42929, 42962):
        parent = lambda tag: root / "pilot" / tag if shot == 39916 else root / "full" / str(shot) / tag
        phase_source = load_omas_json(str(parent("routine-200") / "constraints" / f"{shot}_constraints.json"),
                                     consistency_check=False)
        phases = {round(d.time * 1e6): d.phase for d in classify_equilibrium_regimes(phase_source)}
        out[shot] = {box: {
            "runs": {
                dt: summarize(
                    json.loads((parent(f"{box}-{dt}") / "report.json").read_text()), phases,
                    json.loads((parent(f"{box}-{dt}") / "validation.json").read_text()),
                )
                for dt in (1000, 200)
            },
            "cadence_comparison": compare(parent(f"{box}-1000"), parent(f"{box}-200")),
        } for box in BOXES}
        out[shot]["domain_comparison"] = {
            dt: compare(parent(f"routine-{dt}"), parent(f"b02-{dt}")) for dt in (1000, 200)
        }
    write_report(root / "comparison.json", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
