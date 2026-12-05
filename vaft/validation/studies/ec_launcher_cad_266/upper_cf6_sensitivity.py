"""Reproduce the seven-port upper ECH azimuth sensitivity with one common plasma."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from vaft.code.genray import GENRAYConfig, run
from vaft.code.genray.vest import prepare_vest_ec_scenario
from vaft.data import sample
from vaft.machine_mapping.ec_scenarios import ec_scenario_catalog
from vaft.omas import load, plot_waves_geometry_poloidal, plot_waves_geometry_topview


def _compare_rays(rays):
    if not rays or len({len(ray["r"]) for ray in rays}) != 1:
        return None
    relative_phi = [np.unwrap(ray["phi"]) - ray["phi"][0] for ray in rays]
    return {
        "max_r_delta_m": float(np.max(np.ptp([ray["r"] for ray in rays], axis=0))),
        "max_z_delta_m": float(np.max(np.ptp([ray["z"] for ray in rays], axis=0))),
        "max_local_phi_delta_deg": float(np.rad2deg(np.max(np.ptp(relative_phi, axis=0)))),
        "max_remaining_power_delta_w": float(np.max(np.ptp([ray["power"] for ray in rays], axis=0))),
    }


def _plot_ports(directory, cases):
    from matplotlib import pyplot as plt

    fig, (rz, xy) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    mapped = {f"{port} ({phi_deg:g}°)": ods for port, phi_deg, ods in cases}
    reference = cases[0][2]
    outline = "equilibrium.time_slice.0.boundary.outline"
    rz.plot(reference[f"{outline}.r"], reference[f"{outline}.z"],
            color="0.45", linestyle="--", label="Translated plasma boundary")
    plot_waves_geometry_poloidal(mapped, ax=rz, legend=False)
    plot_waves_geometry_topview(mapped, ax=xy, legend=False)
    for line in rz.lines[1:]:
        line.set_color("tab:blue")
    for (_, phi_deg, _), line in zip(cases, list(xy.lines), strict=True):
        phi = np.deg2rad(phi_deg)
        xy.plot(0.600 * np.cos(phi), 0.600 * np.sin(phi), marker="o", linestyle="none",
                color=line.get_color(), markersize=4)
    rz.set_title("Poloidal projection")
    rz.legend(rz.lines[:2], ("Translated plasma boundary", "CF6 traces"),
              loc="lower center", fontsize=8)
    xy.set_title("Machine top view")
    xy.set(xlim=(-0.66, 0.66), ylim=(-0.66, 0.66))
    xy.legend(loc="center", fontsize=8, title="Port azimuth")
    fig.suptitle("Upper CF6 azimuth sensitivity · translated VEST #48224 at 300 ms")
    fig.savefig(directory / "upper_cf6_trajectories.png", dpi=180)
    plt.close(fig)


def main(directory: Path) -> None:
    plasma = load(sample(48224))
    # Lift the sample's Z=+0.36 m chord to the launch height of +0.98 m.
    # Apply the same translation to all GEQDSK Z inputs.
    shift_m = 0.62
    time_slice = "equilibrium.time_slice.0"
    for path in (
        f"{time_slice}.profiles_2d.0.grid.dim2",
        f"{time_slice}.global_quantities.magnetic_axis.z",
        f"{time_slice}.boundary.outline.z",
        "wall.description_2d.0.limiter.unit.0.outline.z",
    ):
        if path in plasma:
            plasma[path] = plasma[path] + shift_m
    plasma["equilibrium.ids_properties.comment"] = "Sensitivity: VEST #48224 translated +0.62 m"
    reference = (
        "VEST packaged #48224 at 300 ms; equilibrium and axisymmetric limiter translated "
        "+0.62 m in Z, electron profiles retained on flux surfaces. Synthetic upper-chord sensitivity."
    )
    scenario = "upper_10kw_2024"
    ports = ec_scenario_catalog()[scenario]["fields"]["port"]["value"]
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    rays = []
    cases = []
    for port in ports:
        config = GENRAYConfig(
            mode="X", time=0.300, power_w=4000, zeff=2, minimum_temperature_ev=1, timeout=180,
            # GENRAY's optional profile writer assumes that the LCFS crosses
            # Z=0. The displaced equilibrium is used for ray output only.
            ray_only=True,
        )
        case, settings = prepare_vest_ec_scenario(
            plasma, config, scenario=scenario, shot=44261, port=port, plasma_reference=reference,
        )
        result = run(case, settings, workdir=directory / port)
        p = result.parsed or {}
        valid = next((ray for ray in p.get("rays", []) if ray["traced"]), None)
        row = {
            "port": port,
            "phi_deg": settings.case_provenance["vest_ec_scenario"]["fields"]["phi_deg"]["value"],
            "success": result.ok,
            "stop_reasons": p.get("stop_reasons"),
            "missing_totals": p.get("missing_totals"),
            "electron_absorption_w": p.get("power_absorbed_electrons_w"),
        }
        if valid is not None:
            row.update(
                start_r_m=float(valid["r"][0]), start_z_m=float(valid["z"][0]),
                arc_m=float(valid["length"][-1]), end_r_m=float(valid["r"][-1]),
                end_z_m=float(valid["z"][-1]),
                toroidal_travel_deg=float(np.rad2deg(np.unwrap(valid["phi"])[-1] - valid["phi"][0])),
                first_ray_power_w=float(valid["power"][0]), last_ray_power_w=float(valid["power"][-1]),
            )
        if result.ok:
            case.save(str(directory / port / "waves_with_inputs.json"))
            rays.append(valid)
            cases.append((port, row["phi_deg"], case))
        else:
            row.update(stderr=result.stderr[-300:], stdout=result.stdout[-300:])
        print(json.dumps(row), flush=True)
        rows.append(row)
    summary = {
        "analysis_type": "sensitivity",
        "plasma_reference": reference,
        "ports": rows,
        "pointwise_spread": _compare_rays(rays) if len(rays) == len(ports) else None,
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if cases:
        _plot_ports(directory, cases)
    if len(cases) != len(ports):
        raise RuntimeError("Some CF6 candidates did not produce complete ray output; see summary.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
