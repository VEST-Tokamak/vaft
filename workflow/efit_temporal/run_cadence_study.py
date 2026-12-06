#!/usr/bin/env python3
"""Qualify the EFIT reconstruction cadence and constraint-averaging window.

Two temporal controls, varied one at a time under one fixed, serialized EFIT
numerical configuration:

* the reconstruction cadence ``dt_EFIT`` -- the spacing of the slices;
* the constraint-averaging half-window ``w`` -- each constraint is the box
  average of the diagnostic samples inside ``[t_i - w, t_i + w]``.

For every case the script forms the constraints, writes the k-files, runs
EFIT once over all slices, and records per slice what the solver reported:
``jflag``/``lflag`` from the a-file, the iteration count and final
Grad-Shafranov residual from the m-file (``cerror``), the total chi-square,
and the wall-clock cost.  Convergence first, smoothness later: the first
question is where finer sampling stops being numerically useful, not what
the equilibrium looks like.

Everything else is held fixed and recorded: the scientific configuration
(``EFITScientificConfig``, with its digest), the initialization policy, the
diagnostic set and weights, the spatial tables.  The termination study
(Open: #171) and the ICINIT temporal-continuation study (Open: #196) own
those settings; this study does not scan them.

Usage::

    PYTHONPATH=. python workflow/efit_temporal/run_cadence_study.py \\
        --eddy-ods /path/to/41524/eddy/omas.json.gz --shot 41524 \\
        --efit ~/git/efit/build-mac/efit/efit --output study/ \\
        --cadences 1.0,0.4,0.2,0.08 --windows 0.5 \\
        --window-scan 1.0,0.5,0.2,0.1

Cadences and windows are in milliseconds.  ``--window-scan`` runs the listed
half-windows at the first cadence.  The input's own ``equilibrium`` (if any)
is discarded: the constraints are rebuilt for every case.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time as _clock
from typing import Any

import numpy as np

import vaft
import vaft.omas
from vaft.database.composition import compose_stage_products
from vaft.code.efit import generate_constraints_ods, parse_iteration_history
from vaft.code.efit.iteration_history import printed_ms
from vaft.code.efit.config import EFITScientificConfig, routine_scientific_config
from vaft.code.efit.slice_name import decode_time_suffix, split_slice_file_name
from vaft.code.efit.magnetic import EFITConfig, prepare_efit_inputs, resolved_efit_configuration, run_efit
from vaft.data import read_aeqdsk
from vaft.data.meqdsk import read_meqdsk

DEFAULT_UNCERTAINTY = [1e-4, 1e-4, 5e-2, 3e-2, 1e-2, 1e-1, 1e-2, 1e-1, 1e-2]
DEFAULT_WEIGHTING = [1, 1, 1, 0.1, 0.1, 0.1, 0.01, 0.01]
DIAGNOSTIC_DT = 4e-5
WRAPPER = Path(__file__).resolve().parents[1] / "automatic_pipeline_1_routine_data_processing" / "generate_constraints_ods.py"


def _wrapper():
    spec = importlib.util.spec_from_file_location("generate_constraints_ods_wrapper", WRAPPER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def plasma_window(ods) -> tuple[float, float, dict]:
    """The routine constraint window: the shared analysis range ∩ the detected plasma."""
    window = _wrapper()._constraint_window(ods, policy=None)
    return float(window.start), float(window.end), dict(window.record)


def slice_times(start: float, end: float, cadence_s: float) -> np.ndarray:
    """Slices at ``cadence_s`` from ``start`` to ``end`` inclusive, snapped to the diagnostics grid."""
    n = int(np.floor((end - start) / cadence_s + 1e-9))
    times = start + cadence_s * np.arange(n + 1)
    return np.round(times / DIAGNOSTIC_DT) * DIAGNOSTIC_DT


_DONE = re.compile(r"Done processing")


def iterations_from_log(text: str) -> list[dict[str, Any]]:
    """Per-slice iteration count, last chi2 and last increment from EFIT's terminal log.

    A view of :func:`vaft.code.efit.parse_iteration_history`, in time
    order. The counter restarting at 1 delimits the slices, and a ``bound``
    error naming a time no slice has yet opens one -- a slice that collapsed
    before its first Picard step is a block with ``iterations_n == 0``, not an
    error charged to the slice before it.

    A slice that printed neither a step nor an error (one below the current
    cut, say) has no block at all, so the blocks are paired with the k-files
    by printed millisecond (:func:`blocks_by_kfile`), never by position.
    """
    return [
        {
            "iterations_n": item.iterations_n,
            "chi2_log": float(item.chi2[-1]) if item.iterations else None,
            "gs_error_log": float(item.error[-1]) if item.iterations else None,
            "bound_error": any(error["routine"] == "bound" for error in item.solver_errors),
            # The millisecond EFIT printed, which blocks_by_kfile pairs on.
            "time_ms": item.time_ms,
        }
        for item in parse_iteration_history(text).slices
    ]


def _key_us(name: str) -> int:
    """``k041524.00320_400`` -> 320400: sort k-files by time, not lexically."""
    return split_slice_file_name(name)[1]


def blocks_by_kfile(kfile_keys: list[str], progress: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pair the log blocks with the k-files by the millisecond EFIT printed.

    A slice that printed nothing (below the current cut, say) has no block,
    so pairing by position would hand its successor's block to it and leave
    the last k-file with none. Each k-file instead takes the first unclaimed
    block of its printed millisecond (:func:`vaft.code.efit.iteration_history.printed_ms`,
    EFIT's floor-with-0.999-ms-round-up), in log order, which also keeps two
    sub-millisecond slices of one millisecond on their own blocks. A k-file
    whose millisecond printed nothing gets no block; a block no k-file claims
    is left out (``len(progress) - len(result)`` of them).
    """
    unclaimed = list(progress)
    paired: dict[str, dict[str, Any]] = {}
    for key in kfile_keys:
        printed = printed_ms(decode_time_suffix(key) / 1.0e6)
        for index, block in enumerate(unclaimed):
            if block.get("time_ms") == printed:
                paired[key] = unclaimed.pop(index)
                break
    return paired


def per_slice_metrics(workdir: Path, shot: int) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for afile in sorted(workdir.glob(f"a0{shot}.*")):
        a = read_aeqdsk(afile)
        key = afile.name.split(".", 1)[1]
        rows[key] = {
            "afile": afile.name,
            "time_ms": float(a.time_ms),
            "jflag": int(a.jflag),
            "lflag": int(a.lflag),
            "chisq": float(a.scalars.get("chisq", float("nan"))),
            "ipmhd": float(a.scalars.get("ipmhd", float("nan"))),
            "betap": float(a.scalars.get("betap", float("nan"))),
            "li": float(a.scalars.get("li", float("nan"))),
            "q95": float(a.scalars.get("q95", float("nan"))),
            "condno": float(a.scalars.get("condno", float("nan"))),
        }
    for mfile in sorted(workdir.glob(f"m0{shot}.*")):
        key = mfile.name.split(".", 1)[1]
        try:
            m = read_meqdsk(mfile)
        except Exception as error:  # a truncated m-file is a finding, not a crash
            rows.setdefault(key, {})["mfile_error"] = str(error)[:120]
            continue
        row = rows.setdefault(key, {})
        cerror = m._at("cerror", 0)
        if cerror is not None:
            errors = np.asarray(cerror, dtype=float).reshape(-1)
            errors = errors[np.isfinite(errors)]
            row["iterations_n"] = int(errors.size)
            row["gs_residual_final"] = float(errors[-1]) if errors.size else float("nan")
        for name in ("chitot", "chifin", "cchisq"):
            value = m._at(name, 0)
            if value is not None:
                array = np.asarray(value, dtype=float).reshape(-1)
                if array.size:
                    row["chi_total"] = float(array[-1])
                    break
    return [rows[key] for key in sorted(rows)]


def count_below_current_cut(slices: list[dict[str, Any]], current_cut: float) -> int:
    """Slices EFIT treats as vacuum: ``abs(Ip)`` under the ``CUTIP`` the k-file carries."""
    return sum(
        1
        for row in slices
        if row.get("constraint_ip") is not None and abs(float(row["constraint_ip"])) < current_cut
    )


def run_case(
    source, *, shot: int, times: np.ndarray, window_s: float, workdir: Path,
    efit: str, tables: str, scientific: EFITScientificConfig, uncertainty, weighting,
) -> dict[str, Any]:
    ods = copy.deepcopy(source)
    if "equilibrium" in ods:
        del ods["equilibrium"]
    ods["equilibrium.time"] = times
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    started = _clock.perf_counter()
    generate_constraints_ods(
        ods, shot, str(workdir), tables, times, list(uncertainty), list(weighting),
        broken=[], fit=0, average_window=window_s,
    )
    constraints_seconds = _clock.perf_counter() - started
    config = EFITConfig(
        executable=efit, workdir=workdir, shot=shot, times=times.tolist(), args=("129",),
        profile=scientific.profile, initialization=scientific.initialization,
        numerics=scientific.numerics, constraints=scientific.constraints,
    )
    inputs = prepare_efit_inputs(ods, config)
    started = _clock.perf_counter()
    result = run_efit(inputs, config)
    efit_seconds = _clock.perf_counter() - started
    slices = per_slice_metrics(workdir, shot)
    log_path = workdir / "run_efit.out"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else result.stdout
    progress = iterations_from_log(log_text)
    bound_errors = log_text.count("ERROR in bound")
    # k-files are processed in stdin order == ascending time, but a slice
    # that printed nothing has no block, so the blocks are matched on the
    # millisecond EFIT printed rather than on position (cold review F5).
    kfile_keys = [path.name.split(".", 1)[1] for path in sorted(inputs.kfiles, key=lambda p: _key_us(p.name))]
    by_key = blocks_by_kfile(kfile_keys, progress)
    # The constraint current per slice, so a slice EFIT never wrote can be
    # explained (below CUTIP) rather than merely counted as failed.
    constraints_ip = {}
    try:
        from omas import load_omas_json

        product = load_omas_json(str(workdir / f"{shot}_constraints.json"), consistency_check=False)
        for i, t_slice in enumerate(np.asarray(product["equilibrium.time"], dtype=float)):
            constraints_ip[int(round(t_slice * 1e6))] = float(product[f"equilibrium.time_slice.{i}.constraints.ip.measured"])
    except Exception:
        pass
    by_afile = {row["afile"].split(".", 1)[1]: row for row in slices if row.get("afile")}
    slices = []
    for key, t_slice in zip(kfile_keys, times):
        row = by_afile.get(key, {"afile": None, "time_ms": float(t_slice * 1e3), "jflag": 0, "lflag": None})
        row["time_s"] = float(t_slice)
        row["kfile"] = f"k0{shot}.{key}"
        row["constraint_ip"] = constraints_ip.get(int(round(t_slice * 1e6)))
        row.update(by_key.get(key, {}))
        slices.append(row)
    converged = [row for row in slices if row.get("jflag") == 1]
    current_cut = float(config.scientific_config().initialization.current_threshold)
    iterations = [block["iterations_n"] for block in progress if block["iterations_n"]]
    chisq = [row["chisq"] for row in converged if np.isfinite(row.get("chisq", np.nan))]
    return {
        "n_slices": int(times.size),
        "cadence_ms": float(np.median(np.diff(times)) * 1e3) if times.size > 1 else None,
        "window_ms": window_s * 1e3,
        "samples_per_slice_window": int(round(2 * window_s / DIAGNOSTIC_DT)) + 1,
        "returncode": result.returncode,
        "status": result.status,
        "afiles": len(result.afiles),
        "mfiles": len(result.mfiles),
        "log_slices": len(progress),
        "log_slices_unpaired": len(progress) - len(by_key),
        "bound_errors": bound_errors,
        "converged": len(converged),
        "failed": int(times.size) - len(converged),
        # The cut of the configuration this run was written with, on |Ip| as
        # EFIT applies it -- not a literal: the k-file's CUTIP is what decides
        # whether a slice was attempted.
        "current_cut": current_cut,
        "below_current_cut": count_below_current_cut(slices, current_cut),
        "iterations": {
            "median": float(np.median(iterations)) if iterations else None,
            "max": int(max(iterations)) if iterations else None,
        },
        "chisq": {
            "median": float(np.median(chisq)) if chisq else None,
            "max": float(max(chisq)) if chisq else None,
        },
        "seconds": {"constraints": constraints_seconds, "efit": efit_seconds,
                    "efit_per_slice": efit_seconds / max(int(times.size), 1)},
        "configuration": resolved_efit_configuration(config),
        "slices": slices,
    }


def markdown(payload: dict[str, Any]) -> str:
    cuts = sorted({case["current_cut"] for case in payload["cases"].values() if case.get("current_cut") is not None})
    below = f"below {cuts[0] / 1.0e3:g} kA" if len(cuts) == 1 else "below CUTIP"
    lines = [
        f"| case | cadence [ms] | window [ms] | slices | {below} | converged | bound errors | median iter | max iter | median chi2 | EFIT s/slice |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, case in payload["cases"].items():
        chi = case["chisq"]["median"]
        lines.append(
            f"| {name} | {case['cadence_ms']:.2f} | {case['window_ms']:.2f} | {case['n_slices']} | "
            f"{case['below_current_cut']} | {case['converged']} | {case['bound_errors']} | "
            f"{case['iterations']['median']} | {case['iterations']['max']} | "
            f"{'-' if chi is None else f'{chi:.3g}'} | {case['seconds']['efit_per_slice']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eddy-ods", required=True, type=Path)
    # See ab_efit_table.py: defaults to --eddy-ods so a self-contained
    # `pipeline-until-efit` product needs only one path.
    parser.add_argument("--diagnostics-ods", default=None, type=Path, help="The diagnostics product the eddy product was computed from (default: --eddy-ods).")
    parser.add_argument("--shot", required=True, type=int)
    parser.add_argument("--efit", required=True, help="EFIT executable.")
    parser.add_argument("--tables", default=None, help="EFIT table directory (default: the packaged baseline, resolved by vaft.code.efit.tables.green_table_dir).")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cadences", default="1.0,0.4,0.2,0.08", help="ms, comma-separated.")
    parser.add_argument("--windows", default="0.5", help="Half-windows [ms] used with every cadence.")
    parser.add_argument("--window-scan", default="", help="Half-windows [ms] run at the first cadence only.")
    parser.add_argument("--tstart", type=float, default=None)
    parser.add_argument("--tend", type=float, default=None)
    parser.add_argument("--max-slices", type=int, default=None, help="Truncate every case to this many slices (smoke runs).")
    args = parser.parse_args(argv)
    if args.tables is None:
        from vaft.code.efit.tables import green_table_dir

        args.tables = green_table_dir()

    # strict=False for the same reason as the A/B table harness: a study may be
    # pointed at assembled products, and the time-grid check still runs.
    source, _ = compose_stage_products(
        diagnostics=args.diagnostics_ods or args.eddy_ods, eddy=args.eddy_ods, strict=False
    )
    if args.tstart is None or args.tend is None:
        start, end, record = plasma_window(source)
    else:
        start, end, record = float(args.tstart), float(args.tend), {"source": "argument"}
    scientific = routine_scientific_config()
    cadences = [float(v) for v in args.cadences.split(",") if v.strip()]
    windows = [float(v) for v in args.windows.split(",") if v.strip()]
    scan = [float(v) for v in args.window_scan.split(",") if v.strip()]
    plan = [(c, w) for c in cadences for w in windows] + [(cadences[0], w) for w in scan if w not in windows]

    args.output.mkdir(parents=True, exist_ok=True)
    cases: dict[str, Any] = {}
    for cadence_ms, window_ms in plan:
        times = slice_times(start, end, cadence_ms * 1e-3)
        if args.max_slices:
            times = times[: args.max_slices]
        name = f"dt{cadence_ms:g}ms_w{window_ms:g}ms"
        print(f"{name}: {times.size} slices {times[0]:.4f}-{times[-1]:.4f} s", flush=True)
        cases[name] = run_case(
            source, shot=args.shot, times=times, window_s=window_ms * 1e-3, workdir=args.output / name,
            efit=args.efit, tables=args.tables, scientific=scientific,
            uncertainty=DEFAULT_UNCERTAINTY, weighting=DEFAULT_WEIGHTING,
        )
        c = cases[name]
        print(f"  converged {c['converged']}/{c['n_slices']}, EFIT {c['seconds']['efit']:.1f} s", flush=True)
    payload = {
        "schema_version": 1,
        "shot": args.shot,
        "window": {"start": start, "end": end, "record": record},
        "held_fixed": {
            "scientific_sha256": scientific.sha256,
            "scientific": scientific.to_dict(),
            "initialization": "independent slices (k-file default)",
            "tables": args.tables,
            "diagnostic_dt_s": DIAGNOSTIC_DT,
            "uncertainty": DEFAULT_UNCERTAINTY,
            "weighting": DEFAULT_WEIGHTING,
            "channel_selection": "projected validity only (no manual list)",
        },
        "cases": cases,
    }
    (args.output / "study.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    (args.output / "study.md").write_text(markdown(payload))
    print(markdown(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
