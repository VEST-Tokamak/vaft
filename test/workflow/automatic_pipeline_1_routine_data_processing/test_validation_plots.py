"""Canonical post-generation validation plots for the FileDB pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from vaft.database.filedb import FileDB
from vaft.plot.registry import canonical_names
from vaft.database.production_qa import (
    STAGE_VALIDATION_PLOTS,
    ValidationPlot,
    raw_acquisition_qa_model,
    render_stage_plots,
    stage_plot_filenames,
    stages,
)
from vaft.validation.stage_evidence import STAGE_PRECONDITIONS

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_DIR = REPO_ROOT / "workflow" / "automatic_pipeline_1_routine_data_processing"
sys.path.insert(0, str(WORKFLOW_DIR))

from paths import FILEDB, SHOT_FIRST, PipelinePaths  # noqa: E402

BASE_DIR = "/srv/vest.filedb/public"
FAMILY = "magnetic"
SHOT = 41234
MACHINE_VERSION = "vest-45968-plus-pf2507"
REQUIRED_RAW_FIELDS = (1, 12, 25, 59, 109)


from vaft.database.corrective_lineage import CORRECTIVE_LINEAGE  # noqa: E402

def _rule_filedb(root: str) -> FileDB:
    filedb = FileDB(root)
    filedb.root = PurePosixPath(filedb.root.as_posix())
    return filedb


@pytest.fixture(scope="module")
def sample_ods():
    from vaft.omas.sample import sample_ods as load

    return load()


def _raw_payload():
    rng = np.random.default_rng(20260827)
    payload = {
        "shot": SHOT,
        "fields": {
            str(code): {
                "type": "fast" if code % 2 else "slow",
                "data": (rng.normal(size=64) * code).tolist(),
            }
            for code in (*REQUIRED_RAW_FIELDS, 7, 8)
        },
    }
    payload["fields"]["8"]["data"] = [0.0] * 64
    payload["fields"]["7"]["data"] = []
    payload["field_quality"] = {"7": "empty", "8": "all_zero"}
    return payload


# --- the declared contract -------------------------------------------------

def test_every_declared_ods_plot_is_a_registered_canonical_renderer():
    registered = set(canonical_names())
    for stage, entries in STAGE_VALIDATION_PLOTS.items():
        for entry in entries:
            if entry.kind != "ods":
                continue
            assert entry.plot in registered, (stage, entry.plot)


def test_filenames_are_unique_and_deterministic_within_a_stage():
    for stage in stages():
        names = stage_plot_filenames(stage)
        assert len(names) == len(set(names)), stage
        assert all(name.endswith(".png") for name in names), stage
        required = stage_plot_filenames(stage, required_only=True)
        # The corrective (Thomson lineage) stages are optional by design: most shots
        # have no Thomson upload and record `unavailable` (production_qa).
        assert required or stage in CORRECTIVE_LINEAGE, f"{stage} declares no required validation plot"
        assert list(required) == [name for name in names if name in set(required)]


def test_the_declared_stage_set():
    assert set(stages()) == {
        "chease",
        "diagnostics",
        "eddy",
        "efit",
        "mhd_linear",
        "raw",
        "static",
    } | (set(CORRECTIVE_LINEAGE) - {"hard_x_rays"})


def test_unknown_kind_and_empty_plot_name_are_refused():
    with pytest.raises(ValueError, match="unknown validation-plot kind"):
        ValidationPlot("plasma_current_time", kind="hdf5")
    with pytest.raises(ValueError, match="must name a renderer"):
        ValidationPlot("")


# --- canonical FileDB placement --------------------------------------------

def test_plot_paths_resolve_to_the_canonical_plot_artifact():
    paths = PipelinePaths(BASE_DIR, FILEDB)
    filedb = _rule_filedb(BASE_DIR)

    assert paths.stage_plot(SHOT, "diagnostics", "magnetics_overview.png") == str(
        filedb.omas("diagnostics", shot=SHOT, artifact="plot") / "magnetics_overview.png"
    )
    assert paths.stage_plot_manifest(SHOT, "diagnostics") == str(
        filedb.omas("diagnostics", shot=SHOT, artifact="metadata") / "plot_manifest.json"
    )
    assert paths.static_plot(MACHINE_VERSION, "machine_geometry_poloidal.png") == str(
        filedb.omas("static", machine_version=MACHINE_VERSION, artifact="plot")
        / "machine_geometry_poloidal.png"
    )
    assert paths.raw_plot(SHOT, "raw_overview_acquisition.png") == str(
        filedb.raw(SHOT) / "plot" / "raw_overview_acquisition.png"
    )
    assert paths.code_plot_dir(SHOT, "chease") == str(filedb.chease(SHOT, family=FAMILY, artifact="plot"))
    assert paths.chease_plot_manifest(SHOT) == str(
        filedb.chease(SHOT, family=FAMILY, artifact="plot") / "plot_refined_gfiles_generated.txt"
    )
    assert paths.stage_plot(SHOT, "chease", "chease_refinement_summary.png") == str(
        filedb.omas("chease", shot=SHOT, family=FAMILY, artifact="plot") / "chease_refinement_summary.png"
    )
    assert paths.stage_plot_manifest(SHOT, "chease") == str(
        filedb.omas("chease", shot=SHOT, family=FAMILY, artifact="metadata") / "plot_manifest.json"
    )
    assert paths.chease_runs(SHOT) == str(
        filedb.chease(SHOT, family=FAMILY, artifact="output") / "chease_runs.json"
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda paths: paths.stage_plot(SHOT, "diagnostics", "a.png"),
        lambda paths: paths.stage_plot_manifest(SHOT, "diagnostics"),
        lambda paths: paths.static_plot(MACHINE_VERSION, "a.png"),
        lambda paths: paths.raw_plot(SHOT, "a.png"),
        lambda paths: paths.code_plot(SHOT, "chease", "a.png"),
        lambda paths: paths.chease_plot_manifest(SHOT),
    ],
)
def test_plot_paths_have_no_legacy_shot_first_equivalent(call):
    paths = PipelinePaths(BASE_DIR, SHOT_FIRST)
    with pytest.raises(ValueError, match="canonical FileDB artifact"):
        call(paths)


def test_wildcard_patterns_keep_the_snakemake_wildcards():
    paths = PipelinePaths(BASE_DIR, FILEDB)
    assert paths.shot_pattern("stage_plot", "diagnostics", "magnetics_overview.png") == (
        f"{BASE_DIR}/omas/diagnostics/{{shot}}/plot/magnetics_overview.png"
    )
    assert paths.version_pattern("static_plot", "machine_geometry_poloidal.png") == (
        f"{BASE_DIR}/omas/static/{{machine_version}}/plot/machine_geometry_poloidal.png"
    )


# --- execution -------------------------------------------------------------

def test_stage_writes_exactly_the_declared_files(tmp_path, sample_ods):
    directory = tmp_path / "plot"
    manifest = render_stage_plots("diagnostics", sample_ods, directory)

    generated = {row["file"] for row in manifest["plots"] if row["status"] == "generated"}
    assert generated == {path.name for path in directory.iterdir()}
    assert generated <= set(stage_plot_filenames("diagnostics"))
    assert set(stage_plot_filenames("diagnostics", required_only=True)) <= generated
    for path in directory.iterdir():
        assert path.stat().st_size > 1000, path


def test_manifest_records_the_persisted_files_and_what_else_is_available(
    tmp_path, sample_ods
):
    manifest = render_stage_plots("diagnostics", sample_ods, tmp_path / "plot")
    assert manifest["stage"] == "diagnostics"
    for row in manifest["plots"]:
        if row["status"] != "generated":
            continue
        target = tmp_path / "plot" / row["file"]
        assert row["bytes"] == target.stat().st_size
        assert len(row["sha256"]) == 64
    assert "plasma_current_time" in manifest["available"]
    assert len(manifest["available"]) > len(manifest["plots"])


def test_an_absent_optional_ids_is_reported_and_does_not_fail_the_stage(
    tmp_path, sample_ods
):
    manifest = render_stage_plots("diagnostics", sample_ods, tmp_path / "plot")
    skipped = {row["name"]: row for row in manifest["plots"] if row["status"] == "skipped"}
    # Shot 39915 carries no interferometer.
    assert "interferometer_overview" in skipped
    assert "does not carry the data" in skipped["interferometer_overview"]["reason"]
    assert not (tmp_path / "plot" / "interferometer_overview.png").exists()


def test_a_required_plot_without_data_is_an_actionable_failure(tmp_path):
    from omas import ODS

    with pytest.raises(ValueError, match="required validation plot"):
        render_stage_plots("diagnostics", ODS(consistency_check=False), tmp_path / "plot")


def test_rendering_is_deterministic_for_the_same_input(tmp_path, sample_ods):
    first = render_stage_plots("diagnostics", sample_ods, tmp_path / "a")
    second = render_stage_plots("diagnostics", sample_ods, tmp_path / "b")
    digests = {
        row["name"]: row["sha256"] for row in first["plots"] if row["status"] == "generated"
    }
    for row in second["plots"]:
        if row["status"] == "generated":
            assert row["sha256"] == digests[row["name"]], row["name"]


def test_unknown_stage_names_the_declared_stages():
    with pytest.raises(KeyError, match="declared stages are"):
        render_stage_plots("no_such_stage", None, "/tmp")


# --- raw acquisition QA ----------------------------------------------------

def test_raw_qa_summarizes_coverage_quality_and_mandatory_signals():
    model = raw_acquisition_qa_model(_raw_payload(), required_fields=REQUIRED_RAW_FIELDS)
    titles = [getattr(panel, "title", "") for panel in model.models]
    assert any("Sample coverage" in title for title in titles)
    assert any("Zero / non-finite" in title for title in titles)
    # Representative mandatory signals, not one panel per raw field.
    signal_panels = [title for title in titles if title.startswith("Field ")]
    assert 0 < len(signal_panels) <= 4
    assert "7 fields, 2 flagged" in model.suptitle

    fractions = model.models[1]
    zero = dict(zip(fractions.series[0].x.tolist(), fractions.series[0].y.tolist()))
    non_finite = dict(zip(fractions.series[1].x.tolist(), fractions.series[1].y.tolist()))
    assert zero[8.0] == 1.0  # flatlined channel
    assert zero[7.0] == 1.0 and non_finite[7.0] == 1.0  # empty channel
    assert zero[1.0] == 0.0


def test_raw_stage_writes_one_compact_overview(tmp_path):
    directory = tmp_path / "plot"
    manifest = render_stage_plots(
        "raw",
        _raw_payload(),
        directory,
        shot=SHOT,
        required_fields=REQUIRED_RAW_FIELDS,
    )
    assert [path.name for path in directory.iterdir()] == ["raw_overview_acquisition.png"]
    assert manifest["plots"][0]["status"] == "generated"
    assert "available" not in manifest


def test_raw_payload_without_fields_is_reported():
    with pytest.raises(ValueError, match="no 'fields' mapping"):
        raw_acquisition_qa_model({"shot": SHOT})


# --- Snakemake tracking ----------------------------------------------------

def test_snakefile_declares_required_plots_as_real_outputs():
    source = (WORKFLOW_DIR / "Snakefile").read_text(encoding="utf-8")
    # Outputs are expanded from the registry, so a newly declared required plot
    # cannot become an untracked side effect of an existing rule.
    for rule, helper in (
        ("rule plot_raw:", "plots=raw_plot_outputs()"),
        ("rule plot_static:", "plots=static_plot_outputs()"),
        ("rule plot_diagnostics:", 'plots=stage_plot_outputs("diagnostics")'),
        ("rule plot_eddy:", 'plots=stage_plot_outputs("eddy")'),
        ("rule plot_mhd_linear:", 'plots=stage_plot_outputs("mhd_linear")'),
        ("rule plot_efit:", 'plots=stage_plot_outputs("efit")'),
        ("rule plot_chease:", 'plots=stage_plot_outputs("chease")'),
    ):
        start = source.index(rule)
        block = source[start : source.index("log:", start)]
        assert helper in block, rule
    assert "chease_plot_manifest" in source


def test_stage_plot_paths_cover_every_required_plot():
    paths = PipelinePaths(BASE_DIR, FILEDB)
    for stage in ("diagnostics", "eddy", "efit", "chease"):
        required = stage_plot_filenames(stage, required_only=True)
        patterns = [paths.shot_pattern("stage_plot", stage, name) for name in required]
        assert len(patterns) == len(required)
        assert all("{shot}" in pattern and "/plot/" in pattern for pattern in patterns)

    # `mhd_linear` is one solve's result, so its figures describe one product's
    # ODS and live beside it rather than in a shot-wide directory several
    # products would share. The pattern therefore carries a product wildcard too.
    required = stage_plot_filenames("mhd_linear", required_only=True)
    patterns = [
        paths.product_pattern("stage_plot", "mhd_linear", name) for name in required
    ]
    assert len(patterns) == len(required)
    assert all(
        "{shot}" in pattern and "{product}" in pattern and "/plot/" in pattern
        for pattern in patterns
    )

    source = (WORKFLOW_DIR / "Snakefile").read_text(encoding="utf-8")
    assert 'EMPTY_VALIDATION_STAGES = {"chease", "eddy", "efit", "mhd_linear"}' in source
    # An empty-stage manifest explicitly records every required figure as
    # skipped.  Snakemake must not require those PNGs as static outputs.
    for stage in ("chease", "eddy", "efit", "mhd_linear"):
        assert f'if stage in EMPTY_VALIDATION_STAGES:' in source
        assert f'stage_plot_outputs("{stage}")' in source


def test_generate_stage_plots_writes_the_manifest_the_metadata_references(
    tmp_path, sample_ods
):
    from omas import save_omas_json

    source = tmp_path / "diagnostics.json"
    save_omas_json(sample_ods, str(source))
    metadata = tmp_path / "metadata" / "plot_manifest.json"

    result = subprocess.run(
        [
            sys.executable,
            str(WORKFLOW_DIR / "generate_stage_plots.py"),
            "--stage", "diagnostics",
            "--shot", str(SHOT),
            "--input", str(source),
            "--output-dir", str(tmp_path / "plot"),
            "--metadata", str(metadata),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"},
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    persisted = {path.name for path in (tmp_path / "plot").iterdir()}
    assert {
        row["file"] for row in payload["plots"] if row["status"] == "generated"
    } == persisted
    assert payload["shot"] == SHOT
    # The manifest is tied to the exact product it validated.
    assert payload["input"]["name"] == source.name
    assert len(payload["input"]["sha256"]) == 64


# --- review regressions -----------------------------------------------------

def test_metrics_are_still_computed_for_a_legitimately_empty_product(tmp_path):
    """An empty stage is when its diagnostics matter most.

    `mhd_linear`'s solver-run block explains *why* nothing was mapped, so
    returning early on the empty product dropped it for exactly the shots that
    needed it.
    """
    import json

    from omas import ODS

    manifest_path = tmp_path / "stage_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "modules_modes": {
                    "t=316/dcon/n=1": {"status": "failed", "reason": "solver timeout"},
                    "t=316/rdcon/n=1": {"status": "no_output", "reason": "no .nc found"},
                }
            }
        ),
        encoding="utf-8",
    )
    empty = ODS(consistency_check=False)
    manifest = render_stage_plots(
        "mhd_linear", empty, tmp_path / "plot", stage_manifest=manifest_path
    )

    assert manifest["status"] == "empty"
    assert {row["status"] for row in manifest["plots"]} == {"skipped"}
    # The point of the fix: the diagnosis survives.
    assert "metrics" in manifest
    runs = manifest["metrics"]["solver_runs"]
    assert runs["t=316/dcon/n=1"]["reason"] == "solver timeout"
    assert manifest["metrics"]["solver_status_counts"] == {"failed": 1, "no_output": 1}


def test_a_shot_that_never_formed_a_plasma_is_an_empty_eddy_product(tmp_path):
    """Eddy validation is about where the plasma emerges from the vacuum response.

    Without a plasma current there is no such time; that is a property of the
    shot, not a fault in the reconstruction, so it must not raise.
    """
    from omas import ODS

    vacuum_shot = ODS(consistency_check=False)
    vacuum_shot["dataset_description.data_entry.pulse"] = 41234
    assert "no plasma onset" in STAGE_PRECONDITIONS["eddy"](vacuum_shot)

    manifest = render_stage_plots("eddy", vacuum_shot, tmp_path / "plot")
    assert manifest["status"] == "empty"
    assert {row["status"] for row in manifest["plots"]} == {"skipped"}
    assert not list((tmp_path / "plot").iterdir())
    assert manifest["metrics"]["status"] == "unavailable"


def test_a_real_shot_still_passes_the_eddy_precondition():
    from vaft.omas.sample import sample_ods

    assert STAGE_PRECONDITIONS["eddy"](sample_ods()) is None


def test_a_skipped_or_failed_chease_run_is_an_empty_product(tmp_path):
    """CHEASE disabled, no executable, or every gfile failed to refine.

    `generate_chease_ods.py` writes this minimal ODS on all three paths: no
    `equilibrium.time_slice`, but `equilibrium.code.parameters` still carries
    `records_summary` explaining what happened to each input gfile.
    """
    import json

    from omas import ODS

    empty = ODS(consistency_check=False)
    empty["equilibrium.ids_properties.comment"] = "CHEASE output unavailable: skipped"
    empty["equilibrium.code.name"] = "chease"
    empty["equilibrium.code.parameters"] = json.dumps(
        {
            "comparison_metrics": {},
            "records_summary": [{"input": "g041234.00300", "status": "missing_input"}],
        }
    )
    assert "no refined equilibrium time slice" in STAGE_PRECONDITIONS["chease"](empty)

    manifest = render_stage_plots("chease", empty, tmp_path / "plot")
    assert manifest["status"] == "empty"
    assert {row["status"] for row in manifest["plots"]} == {"skipped"}
    assert not list((tmp_path / "plot").iterdir())
    assert manifest["metrics"]["time_slice_count"] == 0
    assert manifest["metrics"]["records_summary"] == [
        {"input": "g041234.00300", "status": "missing_input"}
    ]


def _stage_plots_module():
    """Load the driver as a module so its helpers can be exercised directly."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_generate_stage_plots", WORKFLOW_DIR / "generate_stage_plots.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_companion_the_composer_cannot_express_is_refused_by_name(monkeypatch):
    """The registry is generic; the composition behind it is not.

    `compose_stage_products` composes a diagnostics product with an eddy one
    specifically, because that pairing is the one with a physical invariant to
    check. A registry entry naming any other companion has to be refused where
    a reader can act on it -- not reach the composer as the wrong argument, and
    not raise `KeyError: 'diagnostics'` from a line that mentions neither the
    stage nor the registry.
    """
    module = _stage_plots_module()
    monkeypatch.setitem(module.STAGE_PLOT_COMPANIONS, "chease", ("efit",))

    # The argument itself is accepted: the registry does declare it.
    assert module._companions("chease", ["efit=/tmp/efit.json"]) == {
        "efit": Path("/tmp/efit.json")
    }

    argv = [
        "generate_stage_plots.py",
        "--stage", "chease",
        "--input", "/tmp/chease.json",
        "--output-dir", "/tmp/plots",
        "--metadata", "/tmp/manifest.json",
        "--compose-with", "efit=/tmp/efit.json",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert "diagnostics + eddy" in str(caught.value)



def _script_env():
    # Keep an existing PYTHONPATH first: a worktree's import shim lives there.
    path = os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), str(REPO_ROOT)) if p)
    return {**os.environ, "PYTHONPATH": path, "MPLBACKEND": "Agg"}


def _eddy_inputs(tmp_path, *, nan_coil=None, with_pf_time=True):
    """A diagnostics and a static product good enough for generate_eddy_ods."""
    import copy

    from omas import ODS

    from vaft.omas import save as save_ods
    from vaft.omas.vest_upstream import build_static_ods, machine_era_for_shot, write_stage_product

    shot = 48700
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    static_path = tmp_path / "static.json"
    write_stage_product(static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json")
    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    if with_pf_time:
        diagnostics["pf_active.time"] = time
    for index in range(len(diagnostics["pf_active.coil"])):
        diagnostics[f"pf_active.coil.{index}.current.time"] = time
        diagnostics[f"pf_active.coil.{index}.current.data"] = (
            np.full_like(time, np.nan) if index == nan_coil else np.zeros_like(time)
        )
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)
    return shot, diagnostics_path, static_path


def _run_eddy(tmp_path, shot, diagnostics, static):
    return subprocess.run(
        [sys.executable, str(WORKFLOW_DIR / "generate_eddy_ods.py"), "--shot", str(shot),
         "--diagnostics-ods", str(diagnostics), "--static-ods", str(static),
         "--output", str(tmp_path / "eddy.json"), "--metadata", str(tmp_path / "eddy-manifest.json"),
         "--filament-r", "0.35", "--filament-z", "0.0", "--filament-fraction", "1.0"],
        capture_output=True, text=True, env=_script_env(),
    )


def test_an_unrecorded_pf_circuit_is_an_eddy_result_and_its_plots_are_empty(tmp_path):
    """An unrecorded PF circuit end to end: generate_eddy_ods exits 0 with no_output; the plot rule writes `empty`."""
    shot, diagnostics, static = _eddy_inputs(tmp_path, nan_coil=4)

    result = _run_eddy(tmp_path, shot, diagnostics, static)
    assert result.returncode == 0, result.stderr[-2000:]
    manifest = json.loads((tmp_path / "eddy-manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "no_output"
    assert manifest["eddy_status"] == (
        "skipped: required input unavailable: PF5 current was not acquired (NaN in pf_active); "
        "the eddy-current solve needs every driven PF circuit"
    )

    metadata = tmp_path / "plot" / "plot_manifest.json"
    plots = subprocess.run(
        [sys.executable, str(WORKFLOW_DIR / "generate_stage_plots.py"), "--stage", "eddy",
         "--shot", str(shot), "--input", str(tmp_path / "eddy.json"),
         "--compose-with", f"diagnostics={diagnostics}",
         "--stage-manifest", str(tmp_path / "eddy-manifest.json"),
         "--output-dir", str(tmp_path / "plot"), "--metadata", str(metadata)],
        capture_output=True, text=True, env=_script_env(),
    )
    assert plots.returncode == 0, plots.stderr[-2000:]
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert payload["status"] == "empty" and "PF5" in payload["reason"]
    assert payload["shot"] == shot and len(payload["input"]["sha256"]) == 64
    assert payload["plots"] and all(row["status"] == "skipped" for row in payload["plots"])


def test_any_other_missing_eddy_input_still_fails_the_rule(tmp_path):
    """A whole diagnostics component missing can be a configuration fault: still loud."""
    shot, diagnostics, static = _eddy_inputs(tmp_path, with_pf_time=False)

    result = _run_eddy(tmp_path, shot, diagnostics, static)
    assert result.returncode != 0
    assert "missing pf_active.time" in result.stderr
    assert not (tmp_path / "eddy-manifest.json").exists()
