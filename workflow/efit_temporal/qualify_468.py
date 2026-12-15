"""Run a controlled #468 case, joined to native EFIT artifacts in microseconds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from omas import load_omas_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "efit_numerics"))
from domain_grid import ROUTINE_DOMAIN, stage_case, verify_table
from qualify_resolution import store, write_report
from run_cadence_study import DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING, _wrapper
from vaft.code.efit import generate_constraints_ods, parse_iteration_history
from vaft.code.efit.config import routine_scientific_config
from vaft.code.efit.magnetic import EFITConfig, prepare_efit_inputs, run_efit
from vaft.code.efit.slice_name import split_slice_file_name, time_to_microseconds
from vaft.data import read_aeqdsk
from vaft.database.composition import compose_stage_products
from vaft.machine_mapping.efund_geometry import vest_acceptance_envelope
from vaft.omas.vest_upstream import build_static_ods, sha256_file
from vaft.validation.efit_channels import efit_probe_count
from vaft.validation.equilibrium import validate_equilibrium
from vaft.validation.equilibrium_regime import classify_equilibrium_regimes

BOXES = {"routine": ROUTINE_DOMAIN, "b02": (0.05, 1.2, -1.3, 1.3)}
ERA = "vest-pre-43017-pf1906"
WINDOW = 0.0005
A_FIELDS = ("rm", "zm", "aminor", "elong", "area", "volume", "q95", "qstar",
            "li", "betap", "chisq", "terror", "ipmhd", "wplasm", "q0", "condno")


def cadence_times(coarse, interval_us):
    start, stop = (time_to_microseconds(t) for t in (coarse[0], coarse[-1]))
    return np.arange(start, stop + 1, interval_us) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("shot", type=int, choices=(39916, 42929, 42962))
    parser.add_argument("box", choices=BOXES)
    parser.add_argument("interval_us", type=int, choices=(1000, 200))
    parser.add_argument("output", type=Path)
    parser.add_argument("--efit", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = args.root.resolve()
    omas = root / "input/filedb/omas"
    eddy = omas / f"eddy/{args.shot}/output/eddy.json.gz"
    diagnostic = omas / f"diagnostics/{args.shot}/output/diagnostics.json.gz"
    source, composition = compose_stage_products(
        diagnostics=diagnostic, eddy=eddy, eddy_manifest=eddy.parents[1] / "metadata/manifest.json",
    )
    wrapper = _wrapper()
    coarse, window = wrapper._select_times(source, "auto", 0.001, None, None)
    nominal = cadence_times(coarse, args.interval_us)
    times, vacuum = wrapper._drop_vacuum_times(source, nominal, average_window=WINDOW)
    print(args.shot, args.box, args.interval_us, len(times), "requested slices", flush=True)
    if "equilibrium" in source:
        del source["equilibrium"]
    source["equilibrium.time"] = times
    table = root / f"tables/{args.box}"
    manifest = verify_table(table, {"grid": (129, 129), "domain": BOXES[args.box]})
    if manifest["machine"]["era"] != ERA:
        raise ValueError("unexpected machine era")
    static, _ = build_static_ods(ERA)
    envelope = vest_acceptance_envelope(static, nw=129, rleft=0.05, rright=1.20)
    stage = stage_case(table, root=output, name="table", envelope=envelope)
    decisions = wrapper._decisions_for(source, times, require_assessment=True)
    recovery = wrapper._recovery_for(1, source, efit_probe_count(source), shot=args.shot)
    constraints = output / "constraints"
    constraints.mkdir()
    started = perf_counter()
    generate_constraints_ods(
        source, args.shot, str(constraints), f"{stage}/", times, DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
        decisions=decisions, recovery=recovery, average_window=WINDOW, expected_table_era=ERA,
    )
    del source
    ods = load_omas_json(str(constraints / f"{args.shot}_constraints.json"), consistency_check=False)
    phases = {time_to_microseconds(t): d.phase for t, d in zip(times, classify_equilibrium_regimes(ods))}
    scientific = routine_scientific_config()
    config = EFITConfig(
        executable=str(args.efit), workdir=output / "run", shot=args.shot, times=times.tolist(), args=("129", "129"),
        profile=scientific.profile, initialization=scientific.initialization, numerics=scientific.numerics,
        constraints=scientific.constraints,
    )
    inputs = prepare_efit_inputs(ods, config)
    expected = [time_to_microseconds(t) for t in times]
    if sorted(split_slice_file_name(p)[1] for p in inputs.kfiles) != expected:
        raise ValueError("constructed k-file times differ from the requested exact clock")
    constraints_seconds = perf_counter() - started
    started = perf_counter()
    result = run_efit(inputs, config)
    efit_seconds = perf_counter() - started
    rows = {t: {"time_us": t, "status": "missing", "phase": phases.get(t)} for t in expected}
    for status in result.slice_statuses:
        row = rows[time_to_microseconds(status.time)]
        row.update(status=status.overall_status, usable=status.usable, failure_codes=status.failure_codes)
    for path in result.afiles:
        native = read_aeqdsk(path)
        row = rows[split_slice_file_name(path)[1]]
        row.update(jflag=native.jflag, lflag=native.lflag, scalars={
            key: native.scalars[key] for key in A_FIELDS if key in native.scalars
        })
    history = parse_iteration_history(
        result.stdout, mfiles=result.meqdsk, kfiles=result.keqdsk, configuration=result.configuration,
    )
    exact = {split_slice_file_name(p)[1] for p in result.mfiles}
    for item in history.slices:
        time_us = time_to_microseconds(item.time)
        if time_us in rows and (args.interval_us == 1000 or time_us in exact and item.mfile):
            rows[time_us].update(iterations=item.iterations_n, exit_path=item.exit_path,
                                 final_residual=float(item.error[-1]) if item.iterations_n else None)
    report = {
        "shot": args.shot, "box": args.box, "domain": BOXES[args.box], "interval_us": args.interval_us,
        "window_half_s": WINDOW, "window": window.record, "table_identity": manifest["table"]["identity"],
        "efit_binary_sha256": sha256_file(args.efit.with_name("efit.bin")),
        "scientific_sha256": scientific.sha256, "configuration": result.configuration,
        "input": composition, "nominal_count": len(nominal), "vacuum": vacuum,
        "seconds": {"constraints": constraints_seconds, "efit_collection": efit_seconds},
        "rows": list(rows.values()), "returncode": result.returncode, "parse_errors": result.parse_errors,
    }
    write_report(output / "report.json", report)
    if result.ods is not None and "equilibrium.time_slice" in result.ods:
        report["storage"] = store(result.ods, output / "equilibrium.h5")
        validation = validate_equilibrium(result.ods, checks=("diagnostic_fit", "verification"))
        write_report(output / "validation.json", validation)
        write_report(output / "report.json", report)
    return 0 if result.ok and report.get("storage") else 1


if __name__ == "__main__":
    raise SystemExit(main())
