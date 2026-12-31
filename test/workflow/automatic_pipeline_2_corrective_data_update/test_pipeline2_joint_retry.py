"""Exercise both corrective upload rules together through a real Snakemake DAG."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import test_hard_x_rays_mapping as hxr
from test_interferometer_corrective import _mat
from test_pipeline2_workflow import WORKFLOW
from test_pipeline2_workflow import pytestmark as workflow_skips

from vaft.database.filedb import FileDB
from vaft.omas import load

pytestmark = workflow_skips
hxr_root = hxr.hxr_root
historic_hxr = hxr.historic_hxr


@pytest.mark.slow
def test_joint_retries_preserve_only_the_failed_stages_product(tmp_path, historic_hxr):
    _, csv, sidecar = historic_hxr
    shot = int(csv.parent.name)
    db = FileDB(tmp_path)  # The fixture already lives under tmp_path/legacy/hard_x_rays.
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    lid = incoming / f"{shot}_ALL_LID.mat"
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "base_dir": str(db.root), "layout": "filedb", "shots": [shot],
        "external": {"data_root": str(incoming)},
        "stages": ["interferometer", "hard_x_rays"],
        "hsds": {"replicate": False}, "plots": {"enabled": False}, "conda": None,
    }), encoding="utf-8")

    def run_both():
        # The rules invoke plain python from the temporary working directory.
        env = os.environ.copy()
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        env["PYTHONPATH"] = str(WORKFLOW.parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-m", "snakemake", "all",
             "--snakefile", str(WORKFLOW / "Snakefile"), "--configfile", str(config),
             "--directory", str(tmp_path), "--cores", "1",
             "--forcerun", "generate_interferometer_ods", "generate_hard_x_rays_ods"],
            env=env, capture_output=True, text=True, timeout=180, check=False,
        )
        assert result.returncode == 0, (result.stdout + result.stderr)[-4000:]

    def check_stage(stage, status):
        product = db.omas_product(stage, shot=shot)
        manifest = json.loads(db.omas_manifest(stage, shot=shot).read_text(encoding="utf-8"))
        assert manifest["stage"] == stage and manifest["shot"] == shot
        assert manifest["status"] == status, manifest
        assert manifest["output"] == {"name": product.name, "sha256": sha256(product.read_bytes()).hexdigest()}
        return manifest

    def check_lid(values):
        manifest = check_stage("interferometer", "success")
        assert manifest["input"]["sources"]["282ghz"]["sha256"] == sha256(lid.read_bytes()).hexdigest()
        ods = load(lid_product, imas_version="3.41.0")
        np.testing.assert_array_equal(ods["interferometer.channel.0.n_e_line.data"], values[:, 0])
        return manifest

    hxr_product = db.omas_product("hard_x_rays", shot=shot)
    lid_product = db.omas_product("interferometer", shot=shot)
    valid_sidecar = sidecar.read_bytes()
    csv_hash = sha256(csv.read_bytes()).hexdigest()
    time = np.array([0.24, 0.26])
    density = np.array([[1e18], [2e18]])
    _mat(lid, shot, time, density)
    run_both()
    initial = check_stage("hard_x_rays", "success")
    assert initial["input"] == {
        "format": "historical_shot_csv",
        "sha256": {str(csv): csv_hash, str(sidecar): sha256(valid_sidecar).hexdigest()},
    }
    hxr_bytes = hxr_product.read_bytes()
    check_lid(density)

    # Only the sidecar's declared CSV checksum is wrong. LID must still advance.
    sidecar.write_bytes(valid_sidecar.replace(csv_hash.encode(), b"0" * 64))
    _mat(lid, shot, time, 2 * density)
    run_both()
    failed = check_stage("hard_x_rays", "failed")
    assert "SHA-256 mismatch" in failed["error"]
    assert failed["input"] == {}
    assert failed["retained_input"] == initial["input"]
    assert hxr_product.read_bytes() == hxr_bytes
    updated = check_lid(2 * density)
    lid_bytes = lid_product.read_bytes()

    # Restore valid JSON with distinct bytes while the new LID upload fails validation.
    sidecar.write_bytes(valid_sidecar + b"\n")
    _mat(lid, shot, time, np.full_like(density, np.nan))
    run_both()
    recovered = check_stage("hard_x_rays", "success")
    assert recovered["input"]["sha256"] == {
        str(csv): csv_hash, str(sidecar): sha256(sidecar.read_bytes()).hexdigest(),
    }
    assert recovered["input"] != initial["input"]
    assert "retained_input" not in recovered
    rejected = check_stage("interferometer", "failed")
    assert "non-finite" in rejected["error"]
    assert rejected["input"] == updated["input"]
    assert lid_product.read_bytes() == lid_bytes
