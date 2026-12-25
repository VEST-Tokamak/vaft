"""Synthetic inverse and frozen pressure checks with native OFT 26.9.

Run with VAFT_OFFLINE=1 VAFT_RUN_OFT_RUNNER_PRESSURE=1 python -B -m pytest
test/packages/code/tokamaker/test_tokamaker_native_runner_pressure.py. The tolerances are empirical
for this fixture only and carry no device or physics validation claim.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

_OPT_IN = "VAFT_RUN_OFT_RUNNER_PRESSURE"
_ATOL = {"pax": 0.001, "Ip": 0.05}
_DONE = "OFT 26.9 inverse and frozen results reloaded"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get(_OPT_IN) != "1", reason=f"set {_OPT_IN}=1 to run native OFT"),
]


def _run_case(workdir, pax):
    import ctypes

    import numpy as np

    from vaft.code import tokamaker
    from vaft.code.tokamaker import _oft

    _oft.import_oft()
    from OpenFUSIONToolkit._interface import oftpy_lib

    assert isinstance(oftpy_lib, ctypes.CDLL)
    version = _oft.oft_version()
    assert version == (26, 9), version

    theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    coils = {
        name: {"rc": 1.45, "zc": z, "w": 0.08, "h": 0.08, "nturns": 10, "coil_set": name}
        for name, z in (("UPPER", 0.25), ("LOWER", -0.25))
    }
    currents = dict.fromkeys(coils, -2500.0)
    mesh = workdir / "mesh.h5"
    assert not mesh.exists()
    inputs = tokamaker.TokaMakerInputs(
        workdir=workdir, shot=1, time=0.01, mesh_file=mesh, mesh_exists=False,
        geometry={
            "limiter": np.column_stack((1 + 0.25 * np.cos(theta), 0.25 * np.sin(theta))),
            "coils": coils,
        },
        coil_currents=currents, targets={"Ip": 100_000.0}, f0=1.0,
    )
    config = tokamaker.TokaMakerConfig(
        workdir=workdir, shot=1, time=0.01, nthreads=1, nl_tol=1e-10, maxits=250,
        init_r0=0.95, init_kappa=1.0, lim_zmax=None, order=3,
        dx_vacuum=0.09, dx_plasma=0.015, dx_coil=0.02, profile_mode="explicit",
        profile_tables={
            "psi_n": [0.0, 1.0], "pprime": [1.0, 0.0], "ffprime": [1.0, 0.0],
            "axis_pressure_Pa": pax,
        },
    )
    a = theta[::16]
    refinement = tokamaker.ShapeRefinement(
        isoflux_points_m=np.column_stack((1 + 0.20 * np.cos(a), 0.225 * np.sin(a))),
        saddle_points_m=np.empty((0, 2)),
        reference_currents_A=currents,
        current_bounds_A=dict.fromkeys(coils, (-4000.0, -1000.0)),
    )
    result = tokamaker.run_tokamaker(
        inputs, config, refinement=refinement, verify_refinement=True, target_atol=_ATOL,
    )
    assert result.ok, result.error
    assert result.mesh_file == mesh and mesh.stat().st_size > 0
    frozen = result.verified_free
    assert frozen is not None
    assert frozen.ok, frozen.error
    for run, directory in ((result, workdir), (frozen, workdir / "verified_free")):
        assert run.gfile.parent == directory and run.gfile.stat().st_size > 0
        reloaded = tokamaker.collect_tokamaker_outputs(directory)
        assert run.stats_file == reloaded.stats_file == directory / "tokamaker_result.json"
        saved = json.loads(run.stats_file.read_text(encoding="utf-8"))
        assert run.scalars["target_diagnostics"] == saved["target_diagnostics"] == (
            reloaded.scalars["target_diagnostics"]
        )


def _finite(value):
    assert type(value) in (int, float) and math.isfinite(value), value
    return value


def _check_sidecar(directory, pax):
    data = json.loads((directory / "tokamaker_result.json").read_text(encoding="utf-8"))
    assert data["converged"] is True
    diagnostics = data["target_diagnostics"]
    assert diagnostics["requested"] == {"Ip": 100_000.0}
    prescribed = diagnostics["prescribed"]
    assert prescribed == data["targets"] == {"Ip": 100_000.0, "pax": pax}
    assert diagnostics["residual_convention"] == "achieved - prescribed"
    assert diagnostics["native_enforcement"] == "unassessed"
    assert diagnostics["tolerance"] == _ATOL
    assert diagnostics["acceptance_scope"] == "selected_targets_only"
    assert diagnostics["checks"] == {"Ip": "within", "pax": "within"}
    assert diagnostics["acceptance"] == "pass"

    evidence = diagnostics["evidence"]
    assert evidence.keys() == prescribed.keys()
    for name, unit, source in (("Ip", "A", "stats.Ip"), ("pax", "Pa", "get_profiles.P")):
        entry = evidence[name]
        assert entry["status"] == "available"
        assert entry["unit"] == unit and entry["source"] == source
        achieved = _finite(entry["achieved"])
        residual = _finite(entry["residual"])
        assert residual == achieved - prescribed[name]
        assert abs(residual) <= _ATOL[name]
    assert evidence["Ip"]["achieved"] == data["stats"]["Ip"]
    assert _finite(evidence["pax"]["psi_n"]) == 0.0
    # With linear pprime and zero edge pressure, P(psi_n) = P(0) * (1 - psi_n)^2.
    # OFT 26.9 samples P_ax at 0.001. Cross-check against this solve's own
    # padded sample, including for the frozen solve without source_profiles.
    padded = _finite(data["stats"]["P_ax"])
    axis = evidence["pax"]["achieved"]
    assert axis - padded > _ATOL["pax"]
    assert padded == pytest.approx(axis * (1 - 0.001) ** 2, rel=1e-10)
    return data


@pytest.mark.parametrize("pax", [500.0, 600.0])
def test_native_runner_pressure(tmp_path, pax):
    # Each inverse/frozen pair shares one FE state and owns its OFT singleton.
    child = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(pax)],
        check=False, cwd=tmp_path, env={**os.environ, "VAFT_OFFLINE": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
    )
    assert child.returncode == 0, child.stdout
    # A native STOP can exit successfully before Python returns from solve().
    assert _DONE in child.stdout.splitlines(), child.stdout

    primary = _check_sidecar(tmp_path, pax)
    frozen = _check_sidecar(tmp_path / "verified_free", pax)
    assert primary["profile_mode"] == "explicit"
    profile = primary["source_profiles"]
    assert profile["psi_n"][0] == 0.0
    assert profile["realized_pressure_Pa"][0] == primary["target_diagnostics"]["evidence"]["pax"]["achieved"]
    assert primary["shape_refinement"]["reference_currents_A"] == {"UPPER": -2500.0, "LOWER": -2500.0}
    assert frozen["shape_constraints_cleared"] is True
    optimized = primary["coil_currents_A"]
    retained = frozen["coil_currents_A"]
    assert optimized.keys() == retained.keys() == {"UPPER", "LOWER"}
    for name, current in optimized.items():
        assert -4000.0 <= _finite(current) <= -1000.0
        assert abs(_finite(retained[name]) - current) <= 1e-6


if __name__ == "__main__" and os.environ.get(_OPT_IN) == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    _run_case(Path.cwd(), float(sys.argv[1]))
    print(_DONE, flush=True)
