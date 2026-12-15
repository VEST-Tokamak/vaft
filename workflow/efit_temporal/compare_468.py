"""Compare full-discharge trajectories at identical physical times for #468."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from omas import load_omas_json

from qualify_468 import BOXES, write_report
from vaft.code.efit.slice_name import time_to_microseconds
from vaft.omas import load
from vaft.process.equilibrium import compare_contours
from vaft.validation.equilibrium_regime import classify_equilibrium_regimes

INTERVALS_US = (1000, 200)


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
        index = {}
        for row in ods["equilibrium.time_slice"].values():
            if "time" not in row:
                raise ValueError(f"{path}: equilibrium slice missing native time")
            t = time_to_microseconds(row["time"])
            if t in index:
                raise ValueError(f"{path}: duplicate native time {t} us")
            index[t] = row
        missing = set(times) - index.keys()
        if missing:
            raise ValueError(f"{path}: missing native times for paired usable slices (us): {sorted(missing)}")
        return index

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


def _read_report(path, *, expected=None):
    report = json.loads((path / "report.json").read_text())
    if expected is not None:
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"{path}: expected {key}={value}, got {report.get(key)!r}")
    box = report.get("box")
    if not isinstance(box, str) or box not in BOXES or report.get("domain") != list(BOXES[box]):
        raise ValueError(f"{path}: invalid box or domain for {box!r}")
    dt = report.get("interval_us")
    if dt not in INTERVALS_US:
        raise ValueError(f"{path}: unsupported interval_us={dt!r}")
    for key in ("shot", "window_half_s", "efit_binary_sha256", "scientific_sha256", "table_identity"):
        if report.get(key) in (None, ""):
            raise ValueError(f"{path}: missing {key}")
    # Vacuum cuts may leave gaps, including at the ends of the nominal clock.
    for row in report["rows"]:
        t = row.get("time_us")
        if type(t) is not int or t % dt:
            raise ValueError(f"{path}: requested time {t!r} is off the {dt} us clock")
    return report


def _validate_pair(reference, candidate):
    for key in ("shot", "window_half_s", "efit_binary_sha256", "scientific_sha256"):
        if reference[key] != candidate[key]:
            raise ValueError(f"reports disagree on {key}")
    a, b = [{row["time_us"]: row for row in r["rows"]} for r in (reference, candidate)]
    if len(a) != len(reference["rows"]) or len(b) != len(candidate["rows"]):
        raise ValueError("duplicate requested time in cadence report")
    boxes = reference["box"], candidate["box"]
    intervals = reference["interval_us"], candidate["interval_us"]
    if boxes[0] == boxes[1]:
        if intervals != INTERVALS_US:
            raise ValueError("a cadence pair must go from 1000 to 200 us")
        if reference["table_identity"] != candidate["table_identity"]:
            raise ValueError("a cadence pair switched EFUND tables")
        if a.keys() - b.keys():
            raise ValueError("a requested reference time is absent from the comparison clock")
    else:
        if boxes != ("routine", "b02") or intervals[0] != intervals[1]:
            raise ValueError("a domain pair must go from routine to b02 at the same interval_us")
        if a.keys() != b.keys():
            raise ValueError("a domain pair must have identical requested times")
    return a, b


def compare(left, right, *, validated_rows=None):
    if validated_rows is None:
        validated_rows = _validate_pair(_read_report(left), _read_report(right))
    a, b = validated_rows
    common = sorted(a)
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
        base = root / "pilot" if shot == 39916 else root / "full" / str(shot)
        paths = {(box, dt): base / f"{box}-{dt}" for box in BOXES for dt in INTERVALS_US}
        reports = {}
        for (box, dt), path in paths.items():
            reports[box, dt] = _read_report(path, expected={"shot": shot, "box": box, "interval_us": dt})

        # Check every pair for this shot before opening the first equilibrium.
        cadence = {box: ((box, 1000), (box, 200)) for box in BOXES}
        domain = {dt: (("routine", dt), ("b02", dt)) for dt in INTERVALS_US}
        pairs = {
            (left, right): _validate_pair(reports[left], reports[right])
            for left, right in (*cadence.values(), *domain.values())
        }

        def compare_pair(left, right):
            return compare(paths[left], paths[right], validated_rows=pairs[left, right])

        phase_source = load_omas_json(str(paths["routine", 200] / "constraints" / f"{shot}_constraints.json"),
                                     consistency_check=False)
        phases = {round(d.time * 1e6): d.phase for d in classify_equilibrium_regimes(phase_source)}
        out[shot] = {box: {
            "runs": {
                dt: summarize(
                    reports[box, dt], phases, json.loads((paths[box, dt] / "validation.json").read_text()),
                )
                for dt in INTERVALS_US
            },
            "cadence_comparison": compare_pair(*cadence[box]),
        } for box in BOXES}
        out[shot]["domain_comparison"] = {dt: compare_pair(*domain[dt]) for dt in INTERVALS_US}
    write_report(root / "comparison.json", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
