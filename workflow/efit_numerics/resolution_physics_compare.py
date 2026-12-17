"""Compare CHEASE, MHD and transport results on the frozen #2596 cohort."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
from omas import ODS

from domain_grid import _module
from qualify_resolution import GRIDS, SMOKE_TIMES, write_report
from resolution_submit_physics import DCON, RDCON
from vaft.code.gacode.neo.outputs import NeoOutputs
from vaft.code.gpec import read_gpec_netcdf
from vaft.data import read_geqdsk
from vaft.machine_mapping.neoclassical import core_profiles_from_neo
from vaft.omas import load

WORKFLOW = Path(__file__).resolve().parents[1]
TRANSPORT_FIELDS = (
    "qe_tglf_W_m2", "qi_tglf_W_m2", "gamma_e_tglf_m2_s",
    "qe_neo_W_m2", "qi_neo_W_m2", "gamma_e_neo_m2_s",
    "gamma_max", "ky_at_gamma_max", "omega_at_gamma_max", "q", "shear",
    "f_neo_qe", "f_neo_qi", "f_neo_gamma_e", "neo_bootstrap_native", "neo_bootstrap_A_m2",
)
STABILITY_FIELDS = (
    "W_t_min", "W_p_min", "W_v_min", "max_di", "n_ca1_negative",
    "n_ca1_evaluated", "delta_prime_max", "delta_prime_frobenius",
    "n_positive_delta_prime",
)


def scalars(reference, candidate, fields):
    output = {}
    for name in fields:
        a, b = reference.get(name), candidate.get(name)
        if all(isinstance(value, (int, float, np.number)) and math.isfinite(value) for value in (a, b)):
            output[name] = {"reference": float(a), "candidate": float(b), "difference": float(b - a)}
    return output


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {"status": "missing"}


def stability(root, shot, time, variant, n):
    return read_json(root / f"stability/{time}/{shot}.{time:05d}/{variant}/nn{n}/result.json")


def delta_prime_surfaces(row):
    raw = row.get("delta_prime_diag")
    if not raw:
        return []
    return [
        {"m": int(m), "psi_n": psi, "delta_prime_real": value}
        for m, psi, value in json.loads(raw)
    ]


def compare_gpec(reference, candidate, time):
    def outputs(root):
        manifest = read_json(root / f"stability/{time}/gpec-n1/run.json")
        records = [row for result in manifest.get("results", ()) for row in result["records"] if row["module"] == "gpec"]
        if not records:
            return None, "missing"
        record = records[0]
        if record["status"] != "completed":
            return None, record["status"]
        try:
            return read_gpec_netcdf(record["workdir"], mode=record["mode"]).control, "completed"
        except (ValueError, OSError) as error:
            return None, f"unreadable: {error}"

    left, a_status = outputs(reference)
    right, b_status = outputs(candidate)
    rows = {"status": [a_status, b_status], "harmonics": {}}
    if left is None or right is None:
        return rows
    if (left.jacobian, left.helicity) != (right.jacobian, right.helicity):
        rows["reason"] = "incompatible GPEC coordinate conventions"
        return rows
    if any(value is None for value in (left.m, left.Phi, left.Phi_x, right.m, right.Phi, right.Phi_x)):
        return rows
    normalized = []
    for control in (left, right):
        normalized.append({
            int(m): phi / source for m, phi, source in zip(control.m, control.Phi, control.Phi_x)
            if abs(source) > 0 and np.isfinite(phi) and np.isfinite(source)
        })
    for m in sorted(normalized[0].keys() & normalized[1].keys()):
        a, b = (values[m] for values in normalized)
        rows["harmonics"][m] = {
            "amplitude_ratio": [float(abs(a)), float(abs(b))],
            "amplitude_change": float(abs(b) - abs(a)),
            "phase_change_deg": float(np.angle(b * a.conjugate(), deg=True)) if abs(a * b) else None,
        }
    return rows


def compare_chease(reference, candidate, shot, time):
    def read(root):
        path = root / f"stability/{time}/chease/g{shot:06d}.{time:05d}"
        return read_geqdsk(path) if path.is_file() else None

    left, right = read(reference), read(candidate)
    if left is None or right is None:
        return {"status": ["missing" if x is None else "available" for x in (left, right)]}
    fields = ("RMAXIS", "ZMAXIS", "SIMAG", "SIBRY", "CURRENT")
    rows = scalars(left, right, fields)
    rows["axis_displacement_mm"] = 1000 * math.hypot(
        right["RMAXIS"] - left["RMAXIS"], right["ZMAXIS"] - left["ZMAXIS"],
    )
    return rows


@lru_cache(maxsize=18)
def toroidal_field(case, shot):
    product = case / f"filedb/omas/efit/magnetic/{shot}/output/efit.json.gz"
    if not product.is_file():
        return {}
    equilibrium = load(product)
    b0 = "equilibrium.vacuum_toroidal_field.b0"
    if b0 not in equilibrium:
        return {}
    return {
        round(float(time) * 1000): float(field)
        for time, field in zip(equilibrium["equilibrium.time"], np.atleast_1d(equilibrium[b0]))
        if np.isfinite(field) and field != 0
    }


def transport(root, arm, build_rows):
    tglf = root / arm / "tglf/tglf-sat3-em-bper"
    neo = root / arm / "neo"
    rows = {
        (round(row["time_efit_s"] * 1000), round(row["r_over_a"], 4)): row
        for row in build_rows(tglf, neo_root=neo)
    }
    for state in neo.glob("*/*/*/state.json"):
        data = read_json(state)
        time = round(data["time_efit_s"] * 1000)
        native_path = state.parent / "neo/outputs.json"
        native = NeoOutputs.read_json(native_path) if native_path.is_file() else None
        if native is None or native.bootstrap_current is None or native.transport is None:
            continue
        b0 = toroidal_field(root, data["shot"]).get(time)
        current_si = np.full(np.size(native.bootstrap_current), np.nan)
        if b0 is not None:
            bootstrap = ODS(consistency_check=False)
            mapping = core_profiles_from_neo(bootstrap, native, time=time / 1000, b0=b0)
            if "j_bootstrap" in mapping["written"]:
                current_si = bootstrap["core_profiles.profiles_1d.0.j_bootstrap"]
        for radius, current, current_a_m2 in zip(
            native.transport["r_over_a"], native.bootstrap_current, current_si,
        ):
            key = (time, round(float(radius), 4))
            row = rows.setdefault(key, {})
            row["neo_status"] = data["status"]
            row["neo_bootstrap_native"] = float(current)
            row["neo_bootstrap_A_m2"] = float(current_a_m2)
    return rows


def compare_transport(reference, candidate, shot, arm, build_rows):
    left = transport(reference, "refit", build_rows)
    right = transport(candidate, arm, build_rows)
    rows = {}
    for time in SMOKE_TIMES[shot]:
        for radius in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            a, b = (data.get((time, radius), {}) for data in (left, right))
            rows[f"{time}/{radius}"] = {
                "tglf_status": [a.get("tglf_status", "missing"), b.get("tglf_status", "missing")],
                "neo_status": [a.get("neo_status", "missing"), b.get("neo_status", "missing")],
                "deltas": scalars(a, b, TRANSPORT_FIELDS),
            }
    return rows


def compare_kinetic(reference, candidate, shot, time):
    def nearest(root):
        product = root / f"filedb/omas/core_profiles/{shot}/output/core_profiles.json.gz"
        if not product.is_file():
            return None
        ods = load(product)
        if "core_profiles.time" not in ods:
            return None
        times = np.asarray(ods["core_profiles.time"]) * 1000
        index = int(np.argmin(abs(times - time)))
        return ods[f"core_profiles.profiles_1d.{index}"] if abs(times[index] - time) <= 0.5 else None

    left, right = map(nearest, (reference, candidate))
    if left is None or right is None:
        return {"status": ["missing" if x is None else "available" for x in (left, right)]}
    rho = np.linspace(0.1, 0.9, 81)
    deltas = {}
    for name in ("density", "temperature", "pressure_thermal"):
        key = f"electrons.{name}"
        profiles = []
        for item in (left, right):
            if key not in item or "grid.rho_tor_norm" not in item:
                break
            radius = np.asarray(item["grid.rho_tor_norm"])
            values = np.asarray(item[key])
            if not (radius.shape == values.shape and np.all(np.diff(radius) > 0)):
                break
            profiles.append(np.interp(rho, radius, values, left=np.nan, right=np.nan))
        if len(profiles) != 2:
            continue
        a, b = profiles
        valid = np.isfinite(a) & np.isfinite(b)
        if np.count_nonzero(valid) < 2:
            continue
        a, b = a[valid], b[valid]
        x = rho[valid]
        deltas[name] = {
            "span_rho_tor_norm": [float(x[0]), float(x[-1])],
            "max_abs": float(np.max(np.abs(b - a))),
            "gradient_max_abs": float(np.max(np.abs(np.gradient(b, x) - np.gradient(a, x)))),
        }
    return {"status": "paired" if deltas else "unassessed", "fields": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-physics", type=Path)
    parser.add_argument("--grid", action="append", choices=GRIDS)
    args = parser.parse_args()
    reference_physics = args.reference_physics or args.physics
    grids = args.grid or [grid for grid in GRIDS if grid != "129x129"]
    sys.path.insert(0, str(WORKFLOW / "transport_atlas"))
    from build_atlas import build_rows

    stability_atlas = _module(WORKFLOW / "stability_atlas/build_atlas.py", "resolution_stability_atlas")
    report = {}
    for shot, times in SMOKE_TIMES.items():
        reference = reference_physics / str(shot) / "129x129"
        report[str(shot)] = comparisons = {}
        for grid in grids:
            candidate = args.physics / str(shot) / grid
            row = {"transport": {
                arm: compare_transport(reference, candidate, shot, arm, build_rows) for arm in ("fixed", "refit")
            }, "slices": {}}
            for time in times:
                cells = {}
                for n in (1, 2):
                    for variant in DCON + RDCON:
                        a, b = [stability(root, shot, time, variant, n) for root in (reference, candidate)]
                        evidence = {
                            "status": [a["status"], b["status"]], "metrics": scalars(a, b, STABILITY_FIELDS),
                            "reason": [a.get("reason"), b.get("reason")],
                        }
                        if variant in {"dcon_mpsi256", "dcon_trunc_mpsi256"}:
                            compare_variant = variant.replace("256", "512")
                            evidence["ideal_verdict"] = [
                                stability_atlas.dcon_sign_class(
                                    record.get("W_t_min"),
                                    stability(root, shot, time, compare_variant, n).get("W_t_min"),
                                )
                                for record, root in zip((a, b), (reference, candidate))
                            ]
                        if variant in {"dcon_mpsi256", "dcon_mpsi512"} and n == 1:
                            keys = ("min_C_A", "psi_n_at_min_C_A", "ballooning_evaluated", "ballooning_unstable")
                            # The atlas only exposes local criteria under this
                            # prefix. The record still identifies the real mesh.
                            evidence["ballooning"] = [
                                {key: value for key, value in stability_atlas.dcon_columns(record, "dcon_full_256").items()
                                 if key in keys}
                                for record in (a, b)
                            ]
                        if variant in RDCON:
                            evidence["delta_prime_diagonal"] = [delta_prime_surfaces(row) for row in (a, b)]
                        if variant == "rdcon_mpsi256":
                            evidence["delta_prime_two_resolution"] = [
                                stability_atlas.pair_surfaces(
                                    delta_prime_surfaces(record),
                                    delta_prime_surfaces(stability(root, shot, time, "rdcon_mpsi512", n)),
                                )
                                for record, root in zip((a, b), (reference, candidate))
                            ]
                        cells[f"{variant}/n{n}"] = evidence
                row["slices"][str(time)] = {
                    "chease": compare_chease(reference, candidate, shot, time),
                    "stability": cells, "gpec": compare_gpec(reference, candidate, time),
                    "kinetic": compare_kinetic(reference, candidate, shot, time),
                }
            comparisons[grid] = row
    write_report(args.output, report)


if __name__ == "__main__":
    main()
