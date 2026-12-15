"""Execute one controlled #2596 reconstruction and record per-slice evidence."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

import domain_grid as study
from vaft.code.efit.toolchain import toolchain_identities
from vaft.omas import load, save
from vaft.omas.process_wrapper import compute_grad_shafranov_residual
from vaft.omas.vest_upstream import build_static_ods, sha256_file
from vaft.machine_mapping.efund_geometry import vest_acceptance_envelope
from vaft.validation.equilibrium import validate_equilibrium

ERA = "vest-pre-43017-pf1906"
GRIDS = {"129x129": (129, 129), "65x129": (65, 129), "65x65": (65, 65)}
SMOKE_TIMES = {39916: (318, 321), 42929: (330, 332), 42962: (333, 335)}


def nested_indices(source_size, target_size):
    if target_size < 2:
        raise ValueError("a nested grid requires at least two points per axis")
    stride, remainder = divmod(source_size - 1, target_size - 1)
    if remainder or stride < 1:
        raise ValueError(f"{target_size} points are not nested within {source_size}")
    return np.arange(0, source_size, stride)


def downsample(ods, grid):
    """Subset rectangular 2-D data only, retaining the measured native profiles."""
    sample = deepcopy(ods)
    for time_slice in sample["equilibrium.time_slice"].values():
        if "profiles_2d" not in time_slice:
            continue
        for profile in time_slice["profiles_2d"].values():
            if profile.get("grid_type.index") != 1:
                continue
            r = np.asarray(profile["grid.dim1"])
            z = np.asarray(profile["grid.dim2"])
            ri = nested_indices(r.size, grid[0])
            zi = nested_indices(z.size, grid[1])
            for name in profile.keys():
                value = profile[name]
                if isinstance(value, np.ndarray) and value.shape == (r.size, z.size):
                    profile[name] = value[np.ix_(ri, zi)]
            profile["grid.dim1"] = r[ri]
            profile["grid.dim2"] = z[zi]
    return sample


def store(ods, path):
    save(ods, path, compression="gzip")
    reread = load(path)
    np.testing.assert_array_equal(reread["equilibrium.time"], ods["equilibrium.time"])
    for index, item in ods["equilibrium.time_slice"].items():
        key = "profiles_2d.0.psi"
        if key in item:
            np.testing.assert_array_equal(reread[f"equilibrium.time_slice.{index}.{key}"], item[key])
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def gs_evidence(ods):
    by_time = {}
    for index, item in ods["equilibrium.time_slice"].items():
        if "time" not in item:
            continue
        time_ms = str(int(round(item["time"] * 1000)))
        try:
            residual = compute_grad_shafranov_residual(ods, time_slice=index)
        except (ValueError, KeyError) as error:
            by_time[time_ms] = {"reason": str(error)}
            continue
        values = residual.relative[np.isfinite(residual.relative)]
        if not values.size:
            by_time[time_ms] = {"reason": "no finite flux-surface residuals"}
            continue
        by_time[time_ms] = {
            "surfaces": int(values.size),
            "rms_relative": float(np.sqrt(np.mean(values**2))),
            "max_abs_relative": float(np.max(np.abs(values))),
        }
    return by_time


def write_report(path, payload):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, choices=GRIDS)
    parser.add_argument("--shot", required=True, type=int, choices=SMOKE_TIMES)
    parser.add_argument("--eddy", required=True, type=Path)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--efit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--domain", nargs=4, type=float, default=study.ROUTINE_DOMAIN)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    if report_path.exists():
        parser.error(f"{report_path} exists; use a separate output directory for a retry")

    grid = GRIDS[args.grid]
    manifest = study.verify_table(args.table, {"grid": grid, "domain": args.domain})
    if manifest["machine"]["era"] != ERA:
        parser.error(f"table era must be {ERA} for this cohort")
    static, _ = build_static_ods(ERA)
    r_min, r_max, *_ = study.ROUTINE_DOMAIN
    envelope = vest_acceptance_envelope(static, nw=129, rleft=r_min, rright=r_max)
    stage = study.stage_case(args.table, root=output, name="table", envelope=envelope)
    omas_root = args.eddy.parents[3]
    diagnostics_path = omas_root / f"diagnostics/{args.shot}/output/diagnostics.json.gz"
    eddy_manifest = args.eddy.parents[1] / "metadata/manifest.json"
    constraints, times, _, baseline = study.prepare_shot(
        args.shot, args.eddy, workdir=output / "constraints", tables=f"{stage}/",
        tstep=0.001, average_window=0.0005,
        requested_ms=SMOKE_TIMES[args.shot] if args.smoke else None,
        diagnostics=diagnostics_path, eddy_manifest=eddy_manifest,
    )
    run = study.run_case(
        constraints, shot=args.shot, times=times, workdir=output / "run",
        efit=str(args.efit.resolve()), grid=grid, baseline=baseline, keep_result=True,
    )
    result = run.pop("result")
    report = {
        "shot": args.shot, "grid": grid, "domain": args.domain, "smoke": args.smoke,
        "requested_ms": np.rint(times * 1000).astype(int).tolist(),
        "eddy_sha256": sha256_file(args.eddy), "diagnostics_sha256": sha256_file(diagnostics_path),
        "table_identity": manifest["table"]["identity"],
        "envelope_sha256": envelope.sha256,
        "toolchain": toolchain_identities({"efit": args.efit.resolve()}),
        "run": run, "status": result.status, "reason": result.reason,
        "slice_statuses": [row.to_dict() for row in result.slice_statuses],
        "configuration": result.configuration, "parse_errors": result.parse_errors,
        "products": {},
    }
    bundled_binary = args.efit.with_name(args.efit.name + ".bin")
    if bundled_binary.is_file():
        report["toolchain"]["efit"]["bundled_binary"] = {
            "path": str(bundled_binary.resolve()), "sha256": sha256_file(bundled_binary),
        }
    report["parsed_grid_sizes"] = sorted({
        (int(item["NW"]), int(item["NH"])) for item in result.geqdsk
    })
    write_report(report_path, report)
    if any(size != grid for size in report["parsed_grid_sizes"]):
        raise ValueError(f"EFIT emitted unexpected grid sizes {report['parsed_grid_sizes']}")
    if args.smoke and not report["parsed_grid_sizes"]:
        return 1
    if result.ods is not None and "equilibrium.time_slice" in result.ods:
        ods = result.ods
        report["native_profile_samples"] = {
            str(int(round(item["time"] * 1000))): len(item["profiles_1d.psi"])
            for item in ods["equilibrium.time_slice"].values()
            if "profiles_1d.psi" in item
        }
        report["products"][args.grid] = store(ods, output / "equilibrium.h5")
        report["gs"] = {"native_grid": gs_evidence(ods)}
        if grid == (129, 129):
            for name in ("65x129", "65x65"):
                sampled = downsample(ods, GRIDS[name])
                report["products"][f"sampled-{name}"] = store(sampled, output / f"sampled-{name}.h5")
                report["gs"][f"sampled-{name}"] = gs_evidence(sampled)
        write_report(report_path, report)
        thomson = args.eddy.parents[3] / "thomson" / str(args.shot) / "output" / "thomson.json.gz"
        diagnostics = load(diagnostics_path)
        if thomson.is_file():
            diagnostics["thomson_scattering"] = load(thomson)["thomson_scattering"]
        write_report(output / "validation.json", validate_equilibrium(ods, diagnostics=diagnostics))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
