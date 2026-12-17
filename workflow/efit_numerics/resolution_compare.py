"""Join #2596 results on shot and integer-millisecond reconstruction time."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import domain_grid as study
from qualify_resolution import GRIDS, SMOKE_TIMES, write_report
from vaft.omas import load
from vaft.omas.confinement import ohmic_confinement_ods
from vaft.process.equilibrium import compare_contours, rational_surfaces


def status_rows(report):
    statuses = {round(row["time"] * 1000): row for row in report["slice_statuses"]}
    return {time: statuses.get(time, {"overall_status": "missing"}) for time in report["requested_ms"]}


def usable(row):
    return all(row.get(key, False) for key in ("runtime_ok", "output_ok", "numerical_ok", "physical_ok"))


def compare_profiles(reference, candidate, paired_times):
    fields = ("pressure", "dpressure_dpsi", "f", "f_df_dpsi", "q", "area", "volume")
    rho = np.linspace(0, 1, 129)
    all_rows = {}
    for name, path in (("reference", reference), ("candidate", candidate)):
        ods = load(path)
        all_rows[name] = {}
        for item in ods["equilibrium.time_slice"].values():
            if "time" in item and "profiles_1d.psi" in item:
                all_rows[name][round(item["time"] * 1000)] = item
    rows = {}
    for time in paired_times:
        left = all_rows["reference"].get(time)
        right = all_rows["candidate"].get(time)
        if left is None or right is None:
            continue
        deltas = {}
        for field in fields:
            key = f"profiles_1d.{field}"
            if key not in left or key not in right:
                continue
            profiles = []
            for item in (left, right):
                psi = item["profiles_1d.psi"]
                value = item[key]
                if len(psi) != len(value) or len(psi) < 2 or psi[-1] == psi[0]:
                    break
                profiles.append(np.interp(rho, (psi - psi[0]) / (psi[-1] - psi[0]), value))
            if len(profiles) == 2:
                difference = np.abs(profiles[1] - profiles[0])
                finite = difference[np.isfinite(difference)]
                if finite.size:
                    deltas[field] = {"samples": int(finite.size), "max_abs": float(finite.max())}
        geometry = {}
        if all("boundary.outline.r" in item and "boundary.outline.z" in item for item in (left, right)):
            try:
                distances = compare_contours(
                    left["boundary.outline.r"], left["boundary.outline.z"],
                    right["boundary.outline.r"], right["boundary.outline.z"],
                )
                geometry["lcfs_mm"] = {key: 1000 * value for key, value in distances.items()}
            except ValueError as error:
                geometry["lcfs_reason"] = str(error)
        resonances = {}
        for name, item in (("reference", left), ("candidate", right)):
            if "profiles_1d.q" not in item:
                continue
            psi = item["profiles_1d.psi"]
            if len(psi) < 2 or psi[-1] == psi[0]:
                continue
            try:
                roots = rational_surfaces(
                    (psi - psi[0]) / (psi[-1] - psi[0]), item["profiles_1d.q"],
                    q_targets=(1, 1.5, 2, 3, 4),
                )
                resonances[name] = [asdict(root) for root in roots]
            except ValueError as error:
                resonances[name] = {"reason": str(error)}
        rows[str(time)] = {"profiles": deltas, "geometry": geometry, "rational_surfaces": resonances}
    return rows


def confinement(path, diagnostic, times):
    if not times:
        return {"status": "no_usable_slices"}
    ods = load(path)
    # The profile/rate routines copy their input with OMAS. Native MEQDSK
    # provenance has string keys such as "0" that OMAS deepcopy treats as
    # array indices. Keep the file intact and omit that private payload from
    # this in-memory power-balance calculation.
    native_slices = "equilibrium.code.parameters.time_slice"
    if native_slices in ods:
        del ods[native_slices]
    requested = set(times)
    indices = [
        index for index, item in ods["equilibrium.time_slice"].items()
        if "time" in item and round(item["time"] * 1000) in requested
    ]
    if not indices:
        return {"status": "no_equilibrium_slices"}
    try:
        series = ohmic_confinement_ods(ods, diagnostics=diagnostic, time_slices=indices)
    except (ValueError, KeyError) as error:
        return {"status": "unavailable", "reason": str(error)}
    rows = {}
    for i, (time, index) in enumerate(zip(series.chain.time, series.eq_index)):
        item = ods[f"equilibrium.time_slice.{index}"]
        values = {k: getattr(series.chain, k)[i] for k in ("w", "dwdt", "p_ohmic", "p_net", "tau_e_net")}
        volume = item.get("global_quantities.volume")
        values["volume_m3"] = float(volume) if volume is not None else np.nan
        rows[str(round(time * 1000))] = {
            **{k: float(v) if np.isfinite(v) else None for k, v in values.items()},
            "reason": str(series.chain.missing_reason[i]),
        }
    return {"status": "evaluated", "voltage_source": series.voltage_source, "slices": rows}


def validation_transitions(reference_path, candidate_path, times):
    def checks(path):
        file = path.parent / "validation.json"
        if not file.is_file():
            return {}
        report = json.loads(file.read_text())
        return {
            f"{category}.{name}": {
                round(row["time"] * 1000): row["status"] for row in value.get("slices", ())
            }
            for category in report.get("summary", {})
            for name, value in report.get(category, {}).items()
            if isinstance(value, dict) and "slices" in value
        }

    reference, candidate = map(checks, (reference_path, candidate_path))
    rows = {}
    for name in sorted(reference.keys() | candidate.keys()):
        before, after = reference.get(name, {}), candidate.get(name, {})
        pairs = [(time, before.get(time, "missing"), after.get(time, "missing")) for time in times]
        rows[name] = {
            "counts": dict(Counter(f"{left} → {right}" for _, left, right in pairs)),
            "transitions": [
                {"time_ms": t, "reference": left, "candidate": right}
                for t, left, right in pairs if left != right
            ],
        }
    return rows


def compare(reference, candidate, reference_path, candidate_path, tag, diagnostic=None):
    before = status_rows(reference)
    after = status_rows(candidate)
    if before.keys() != after.keys():
        raise ValueError("cases have different requested-time cohorts")
    paired = [time for time in before if usable(before[time]) and usable(after[time])]
    scalars = study.compare(reference["run"]["slices"], candidate["run"]["slices"])
    for name in study.CENTIMETRES & scalars["metrics"].keys():
        row = scalars["metrics"][name]
        for key in ("median_abs", "max_abs", "reference_median"):
            row[key] *= 10
        row["unit"] = "mm"

    runtimes = [report["run"]["seconds"] for report in (reference, candidate)]
    sizes = [
        report["products"].get(grid, {}).get("bytes")
        for report, grid in ((reference, "x".join(map(str, reference.get("grid", (129,129))))), (candidate, tag))
    ]
    result = {
        "requested": len(before),
        "reference_status": dict(Counter(row["overall_status"] for row in before.values())),
        "candidate_status": dict(Counter(row["overall_status"] for row in after.values())),
        "status_transitions": [
            {"time_ms": time, "before": before[time]["overall_status"],
             "after": after[time]["overall_status"], "failure_codes": after[time].get("failure_codes", [])}
            for time in before if before[time]["overall_status"] != after[time]["overall_status"]
        ],
        "new_unusable_ms": [time for time in before if usable(before[time]) and not usable(after[time])],
        "paired_usable_ms": paired,
        "runtime_s": runtimes, "compressed_equilibrium_bytes": sizes, "a_file": scalars,
        "validation_status": validation_transitions(reference_path, candidate_path, before),
        "common_grid_gs": {
            str(time): [reference.get("gs", {}).get(
                            "native_grid" if reference.get("grid") == candidate.get("grid") else f"sampled-{tag}", {},
                        ).get(str(time)),
                        candidate.get("gs", {}).get("native_grid", {}).get(str(time))]
            for time in paired
        },
        "common_flux_profile_differences": (
            compare_profiles(reference_path, candidate_path, paired) if paired else {}
        ),
    }
    if diagnostic is not None:
        result["confinement"] = {
            name: {
                "common_times": confinement(path, diagnostic, paired),
                "own_usable_times": confinement(
                    path, diagnostic, [time for time, row in statuses.items() if usable(row)],
                ),
            }
            for name, path, statuses in (("reference", reference_path, before), ("candidate", candidate_path, after))
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="case tree with <shot>/<grid>/report.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, help="staged input tree for the confinement comparison")
    args = parser.parse_args()
    matrix = {}
    for shot in SMOKE_TIMES:
        paths = {tag: args.cases / str(shot) / tag for tag in GRIDS}
        reports = {
            tag: json.loads((path / "report.json").read_text())
            for tag, path in paths.items() if (path / "report.json").is_file()
        }
        comparisons = {}
        diagnostic = None
        if args.inputs is not None:
            path = args.inputs / f"filedb/omas/diagnostics/{shot}/output/diagnostics.json.gz"
            if path.is_file():
                diagnostic = load(path)
        for tag in ("65x129", "65x65"):
            if not {"129x129", tag}.issubset(reports):
                comparisons[tag] = {"status": "missing_runs"}
                continue
            comparisons[tag] = compare(
                reports["129x129"], reports[tag],
                paths["129x129"] / "equilibrium.h5", paths[tag] / "equilibrium.h5", tag, diagnostic,
            )
        matrix[str(shot)] = comparisons
    write_report(args.output, matrix)


if __name__ == "__main__":
    main()
