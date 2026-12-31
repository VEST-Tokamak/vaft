"""Pipeline 2's Snakefile builds the DAG it claims to.

Nothing else in the suite loads this file. It is generated in a `for` loop with
computed rule names, and Snakemake's preprocessor mangles f-strings inside a
Snakefile -- `f"{stage}_ods"` once reached `getattr` as `" thomson _ods "` --
so "does it parse, and does it produce the rules" is worth asserting rather
than discovering on a server.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[3]
    / "workflow"
    / "automatic_pipeline_2_corrective_data_update"
)

def _snakemake_importable() -> bool:
    try:
        import snakemake  # noqa: F401
    except Exception:
        return False
    return True


pytestmark = [
    pytest.mark.skipif(
        not WORKFLOW.exists(), reason="workflow scripts are not part of the distribution"
    ),
    pytest.mark.skipif(
        shutil.which("snakemake") is None and not _snakemake_importable(),
        reason="snakemake is not installed",
    ),
]


from vaft.database.corrective_lineage import CORRECTIVE_LINEAGE, DEFAULT_STAGES  # noqa: E402

EXPECTED_REPLICATED_STAGES = {
    "thomson", "ces", "interferometer", "core_profiles", "composition",
    "ti_inferred", "resistive_zeff", "electron_efit", "kinetic_efit",
}


def _dry_run(
    tmp_path: Path, shot: int = 48226, extra: list[str] | None = None,
    *, base_dir: str | None = None, env: dict | None = None,
    stages: list[str] | None = None,
):
    """``stages`` defaults to the whole lineage so the opt-in stages are exercised too."""
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "base_dir": base_dir or str(tmp_path / "filedb"),
                "layout": "filedb",
                "shots": [shot],
                "external": {"data_root": str(tmp_path / "incoming"), "ces_options": "ids"},
                "kinetic": {"encoding": "raw6", "executable": ""},
                "hsds": {"replicate": False},
                "stages": stages if stages is not None else list(CORRECTIVE_LINEAGE),
                "conda": None,
            }
        ),
        encoding="utf-8",
    )
    return subprocess.run(
        [
            sys.executable, "-m", "snakemake",
            "--snakefile", str(WORKFLOW / "Snakefile"),
            "--configfile", str(config),
            "--directory", str(tmp_path),
            "--cores", "1", "-n",
            *(extra or []),
        ],
        capture_output=True,
        text=True,
        env=env,
    )


def test_the_default_scope_leaves_the_opt_in_stages_out(tmp_path):
    """<Z_eff> = 2 and T_i = T_e reach main by default; the inferred T_i and the resistive Z_eff do not."""
    result = _dry_run(tmp_path, stages=list(DEFAULT_STAGES))
    assert result.returncode == 0, result.stderr
    assert "generate_composition_ods" in result.stdout
    assert "generate_ti_inferred_ods" not in result.stdout
    assert "generate_resistive_zeff_ods" not in result.stdout
    assert "generate_hard_x_rays_ods" not in result.stdout


def test_the_snakefile_parses_and_builds_every_stage(tmp_path):
    result = _dry_run(tmp_path)
    assert result.returncode == 0, result.stderr[-3000:]
    for rule in (
        "generate_thomson_ods",
        "generate_ces_ods",
        "generate_interferometer_ods",
        "generate_core_profiles_ods",
        "generate_composition_ods",
        "generate_ti_inferred_ods",
        "generate_resistive_zeff_ods",
        # A loop binding error can collapse the two EFIT rule names. This checks names only.
        "generate_electron_efit_ods",
        "generate_kinetic_efit_ods",
        "generate_hard_x_rays_ods",
    ):
        assert rule in result.stdout, f"{rule} missing from the DAG\n{result.stdout[-2000:]}"

    # A forced rerun must leave both the product and its manifest in place for the script.
    for stage in ("interferometer", "hard_x_rays"):
        job = _job(result.stdout, f"generate_{stage}_ods")
        output = next(line for line in job.splitlines() if line.strip().startswith("output:"))
        assert output.count("(update)") == 2, output


def test_replication_keeps_only_hxr_local_in_the_full_lineage(tmp_path):
    assert set(CORRECTIVE_LINEAGE) == EXPECTED_REPLICATED_STAGES | {"hard_x_rays"}
    result = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": true}'])
    assert result.returncode == 0, result.stderr[-3000:]
    for stage in EXPECTED_REPLICATED_STAGES:
        assert f"replicate_{stage}_to_hsds" in result.stdout, result.stdout[-2000:]
    assert "omas/hard_x_rays/48226/output/hard_x_rays.json.gz" in _input_line(_job(result.stdout, "all"))
    assert "generate_hard_x_rays_ods" in result.stdout
    assert "replicate_hard_x_rays" not in result.stdout
    assert "plot_hard_x_rays" not in result.stdout


def test_hxr_scope_tracks_archived_inputs_and_keeps_its_product_local(tmp_path):
    root = tmp_path / "filedb" / "legacy" / "hard_x_rays" / "26801"
    root.mkdir(parents=True)
    (root / "26801HXR.csv").touch()
    (root / "provenance.json").touch()
    result = _dry_run(tmp_path, shot=26801, stages=["hard_x_rays"],
                      extra=["--config", 'hsds={"replicate": true}'])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_hard_x_rays_ods")
    assert "26801HXR.csv" in _input_line(job)
    assert "provenance.json" in _input_line(job)
    assert "replicate_hard_x_rays" not in result.stdout
    assert "plot_hard_x_rays" not in result.stdout


def test_the_kinetic_efit_preset_reaches_both_lineages(tmp_path):
    kinetic = 'kinetic={"encoding": "raw6", "executable": "", "kinetic_basis": "magnetic", "efit_preset": "vest_standard"}'
    result = _dry_run(tmp_path, extra=["-p", "--config", kinetic])
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.count('--efit-preset "vest_standard"') == 2, result.stdout[-3000:]
    default = _dry_run(tmp_path, extra=["-p"])
    assert default.returncode == 0 and '--efit-preset ""' in default.stdout  # the library default
    legacy = 'kinetic={"encoding": "raw6", "executable": "", "kinetic_basis": "magnetic", "efit_preset": "routine"}'
    routine = _dry_run(tmp_path, extra=["-p", "--config", legacy])
    assert routine.returncode == 0 and routine.stdout.count('--efit-preset "routine"') == 2


def test_the_kinetic_ladder_rejects_an_explicit_efit_preset(tmp_path):
    kinetic = 'kinetic={"encoding": "raw6", "kinetic_basis": "ladder", "efit_preset": "vest_standard"}'
    result = _dry_run(tmp_path, extra=["--config", kinetic])
    assert result.returncode != 0
    assert "chooses it per slice" in (result.stderr + result.stdout)


def test_the_shot_first_layout_is_refused(tmp_path):
    """These stages have no legacy path; the run must stop rather than invent one."""
    result = _dry_run(tmp_path, extra=["--config", "layout=shot_first"])
    assert result.returncode != 0
    assert "filedb" in (result.stderr + result.stdout)


def test_the_lineage_is_checked_against_the_registry():
    """A stage renamed in the registry must fail the run, not vanish from it."""
    from vaft.database.sources import replicable_stages

    corrective = set(replicable_stages(produced_by="corrective"))
    assert EXPECTED_REPLICATED_STAGES <= corrective, sorted(EXPECTED_REPLICATED_STAGES - corrective)
    assert "hard_x_rays" not in corrective


def test_pipeline2_loads_its_own_config_under_a_run_directory(tmp_path):
    """Regression guard for #1530 in pipeline 2: a run config without `hsds` keeps the workflow's.

    The run directory's config omits the `hsds` section; the workflow default
    (`replicate: false`) must apply, so no replication rule is scheduled -- and a
    `base_dir`-less run config is refused rather than defaulting to the
    production FileDB.
    """
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "base_dir": str(tmp_path / "filedb"), "layout": "filedb", "shots": [48226],
        "external": {"data_root": str(tmp_path / "incoming"), "ces_options": "ids"},
        "kinetic": {"encoding": "raw6", "executable": ""}, "conda": None,
    }), encoding="utf-8")
    base = [sys.executable, "-m", "snakemake", "--snakefile", str(WORKFLOW / "Snakefile"),
            "--directory", str(tmp_path), "--cores", "1", "-n"]
    result = subprocess.run(base + ["--configfile", str(config)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "replicate_" not in result.stdout

    no_base = tmp_path / "no-base.yaml"
    no_base.write_text(json.dumps({"layout": "filedb", "shots": [48226], "conda": None}), encoding="utf-8")
    refused = subprocess.run(base + ["--configfile", str(no_base)], capture_output=True, text=True)
    assert refused.returncode != 0 and "does not set base_dir" in refused.stdout + refused.stderr


def _job(stdout: str, rule: str) -> str:
    """One dry-run job's text: from its ``rule`` line to the next one."""
    return stdout.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]


def _input_line(job: str) -> str:
    return next(line for line in job.splitlines() if line.strip().startswith("input:"))


def test_the_composition_overlay_is_replicated_after_the_measured_core_profiles(tmp_path):
    """Both stages own `core_profiles` in `main`; the later replication wins, so the order is the contract."""
    result = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": true}', "-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    inputs = _input_line(_job(result.stdout, "replicate_composition_to_hsds"))
    assert "omas/core_profiles/48226/metadata/replication.json" in inputs
    # and no other stage is held back by it
    assert "replication.json" not in _input_line(_job(result.stdout, "replicate_core_profiles_to_hsds"))


def test_the_composition_rule_reads_pipeline_ones_products_as_params_not_inputs(tmp_path):
    result = _dry_run(tmp_path, extra=["-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_composition_ods")
    inputs = _input_line(job)
    assert inputs.count("/omas/") == 1 and "core_profiles" in inputs, inputs  # only the measured product
    assert "--efit-product" in job and "--diagnostics-product" in job
    assert "--ionization transient" in job


def test_the_composition_ionization_is_configurable(tmp_path):
    result = _dry_run(tmp_path, extra=["-p", "--config", 'composition={"ionization": "coronal"}'])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "--ionization coronal" in result.stdout


def test_the_run_config_reads_the_filedb_root_from_the_environment(tmp_path):
    """`${VAFT_FILEDB_DIR}` in a pipeline-2 config means the same as in pipeline 1.

    Pipeline 2 read `base_dir` raw, so the reference stayed a literal
    `${VAFT_FILEDB_DIR}` directory name.
    """
    root = tmp_path / "from-env"
    env = dict(os.environ, VAFT_FILEDB_DIR=str(root))
    result = _dry_run(tmp_path, base_dir="${VAFT_FILEDB_DIR}", env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    # Snakemake prints the expanded root with forward slashes on every platform.
    assert root.as_posix() in result.stdout or str(root) in result.stdout, result.stdout[-2000:]
    assert "${VAFT_FILEDB_DIR}" not in result.stdout

    env.pop("VAFT_FILEDB_DIR")
    refused = _dry_run(tmp_path, base_dir="${VAFT_FILEDB_DIR}", env=env)
    assert refused.returncode != 0
    assert "VAFT_FILEDB_DIR" in refused.stdout + refused.stderr


def test_both_kinetic_lineages_read_the_composed_product_and_default_to_species_dilution(tmp_path):
    result = _dry_run(tmp_path, extra=["-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    for stage in ("electron_efit", "kinetic_efit"):
        job = _job(result.stdout, f"generate_{stage}_ods")
        inputs = _input_line(job)
        assert "omas/composition/48226/output/composition" in inputs, inputs
        assert "omas/core_profiles/" not in inputs, "they no longer read the measured product directly"
        assert "--dilution species" in job


def test_the_kinetic_dilution_is_configurable_and_validated(tmp_path):
    result = _dry_run(
        tmp_path,
        extra=["-p", "--config", 'kinetic={"encoding": "raw6", "executable": "", "dilution": "none"}'],
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.count("--dilution none") == 2
    bad = _dry_run(tmp_path, extra=["--config", 'kinetic={"dilution": "partial"}'])
    assert bad.returncode != 0 and "dilution" in (bad.stdout + bad.stderr)


def test_the_inferred_ti_is_a_leaf_read_by_neither_kinetic_lineage(tmp_path):
    """The kinetic EFIT pressure would otherwise be partitioned back into the T_i it was built from."""
    result = _dry_run(tmp_path, extra=["-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_ti_inferred_ods")
    inputs = _input_line(job)
    assert "omas/composition/48226/output/composition" in inputs and "omas/core_profiles/" not in inputs
    assert "--efit-product" in job and "--floor 0.17" in job
    for stage in ("electron_efit", "kinetic_efit"):
        assert "omas/ti_inferred/" not in _input_line(_job(result.stdout, f"generate_{stage}_ods"))


def test_the_inferred_ti_is_replicated_after_the_composition(tmp_path):
    result = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": true}', "-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    inputs = _input_line(_job(result.stdout, "replicate_ti_inferred_to_hsds"))
    assert "omas/composition/48226/metadata/replication.json" in inputs
    assert "omas/ti_inferred/" not in _input_line(_job(result.stdout, "replicate_composition_to_hsds"))


def test_the_ti_inference_floor_and_window_are_configurable(tmp_path):
    result = _dry_run(tmp_path, extra=["-p", "--config", 'ti_inference={"floor": 0.25, "window_s": 0.002}'])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_ti_inferred_ods")
    assert "--floor 0.25" in job and "--window-s 0.002" in job


def test_the_resistive_zeff_is_a_leaf_built_on_the_inferred_ti_product(tmp_path):
    result = _dry_run(tmp_path, extra=["-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_resistive_zeff_ods")
    inputs = _input_line(job)
    assert "omas/ti_inferred/48226/output/ti_inferred" in inputs and inputs.count("/omas/") == 1
    assert "--efit-product" in job
    # Lane Z's estimator has no defaults: every setting is stated on the command line
    for flag in ("--model redl", "--ln-lambda sauter", "--bounds 1.0 8.0", "--i-ni 0.0",
                 "--max-excluded-current 0.05", "--inductive-max 1.0"):
        assert flag in job, flag
    assert "--smoothing-window-s" not in job, "no smoothing unless asked for"
    for stage in ("electron_efit", "kinetic_efit"):
        assert "omas/resistive_zeff/" not in _input_line(_job(result.stdout, f"generate_{stage}_ods"))


def test_the_resistive_zeff_is_replicated_last_after_the_inferred_ti(tmp_path):
    result = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": true}', "-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    inputs = _input_line(_job(result.stdout, "replicate_resistive_zeff_to_hsds"))
    assert "omas/ti_inferred/48226/metadata/replication.json" in inputs
    assert "omas/resistive_zeff/" not in _input_line(_job(result.stdout, "replicate_ti_inferred_to_hsds"))


def test_the_resistive_zeff_settings_are_configurable(tmp_path):
    options = 'resistive_zeff={"model": "sauter", "ln_lambda": 17, "bounds": [1.0, 6.0], "i_ni_a": 500.0, ' \
              '"smoothing": {"window_s": 0.002, "order": 3}, "max_excluded_current": 0.1, "inductive_max": 0.8}'
    result = _dry_run(tmp_path, extra=["-p", "--config", options])
    assert result.returncode == 0, result.stderr[-3000:]
    job = _job(result.stdout, "generate_resistive_zeff_ods")
    for flag in ("--model sauter", "--ln-lambda 17", "--bounds 1.0 6.0", "--i-ni 500.0",
                 "--smoothing-window-s 0.002 --smoothing-order 3", "--max-excluded-current 0.1",
                 "--inductive-max 0.8"):
        assert flag in job, flag


def test_the_stage_scope_narrows_rule_all_to_the_stages_asked_for(tmp_path):
    result = _dry_run(tmp_path, extra=["-p", "--config", 'stages=["thomson","ces"]'])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "rule generate_thomson_ods" in result.stdout and "rule generate_ces_ods" in result.stdout
    for later in ("generate_core_profiles_ods", "generate_composition_ods", "generate_kinetic_efit_ods"):
        assert f"rule {later}" not in result.stdout, later


def test_the_stage_scope_narrows_replication_too(tmp_path):
    result = _dry_run(tmp_path, extra=["--config", 'stages=["thomson","ces"]', 'hsds={"replicate": true}'])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "replicate_thomson_to_hsds" in result.stdout and "replicate_ces_to_hsds" in result.stdout
    assert "replicate_composition_to_hsds" not in result.stdout
    assert "replicate_interferometer_to_hsds" not in result.stdout


def test_a_scope_whose_upstream_is_missing_stops_the_run(tmp_path):
    result = _dry_run(tmp_path, extra=["--config", 'stages=["composition"]'])
    assert result.returncode != 0
    assert "core_profiles" in (result.stdout + result.stderr)


def test_every_stage_gets_a_plot_rule_whose_only_declared_output_is_its_manifest(tmp_path):
    result = _dry_run(tmp_path, extra=["-p"])
    assert result.returncode == 0, result.stderr[-3000:]
    from vaft.database.production_qa import stages as stages_with_plots

    for stage in set(CORRECTIVE_LINEAGE) & set(stages_with_plots()):
        job = _job(result.stdout, f"plot_{stage}")
        assert f"omas/{stage}/48226/output/{stage}" in _input_line(job)
        output = next(line for line in job.splitlines() if line.strip().startswith("output:"))
        assert output.count("/") and output.strip().endswith("plot_manifest.json"), output
        assert f"--stage {stage}" in job and "generate_stage_plots.py" in job


def test_the_plots_can_be_switched_off_and_follow_the_stage_scope(tmp_path):
    off = _dry_run(tmp_path, extra=["-p", "--config", 'plots={"enabled": false}'])
    assert off.returncode == 0, off.stderr[-3000:]
    assert "rule plot_" not in off.stdout
    scoped = _dry_run(tmp_path, extra=["--config", 'stages=["thomson","ces"]'])
    assert scoped.returncode == 0, scoped.stderr[-3000:]
    assert "rule plot_thomson" in scoped.stdout and "rule plot_composition" not in scoped.stdout


def test_a_switch_given_as_false_on_the_command_line_is_off(tmp_path):
    """`--config key={"x": false}` arrives as the string "false"; read as truthy it would enable replication."""
    off = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": false}', 'plots={"enabled": false}'])
    assert off.returncode == 0, off.stderr[-3000:]
    assert "replicate_" not in off.stdout and "rule plot_" not in off.stdout
    on = _dry_run(tmp_path, extra=["--config", 'hsds={"replicate": true}'])
    assert "replicate_thomson_to_hsds" in on.stdout
