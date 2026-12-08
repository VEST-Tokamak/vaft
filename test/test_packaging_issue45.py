"""Regression guard for #45: package data, manifest and default configuration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_apache_license_exists_and_matches_project_metadata():
    license_path = ROOT / "LICENSE"
    text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0, January 2004" in text

    project = _pyproject()["project"]
    assert project["license"]["file"] == "LICENSE"
    assert (
        "License :: OSI Approved :: Apache Software License" in project["classifiers"]
    )


def test_uv_sources_do_not_reference_missing_local_vendor_paths():
    sources = _pyproject().get("tool", {}).get("uv", {}).get("sources", {})
    for entries in sources.values():
        if isinstance(entries, dict):
            entries = [entries]
        for entry in entries:
            if "path" in entry:
                assert (ROOT / entry["path"]).exists(), entry["path"]


def test_runtime_configuration_is_declared_as_package_data():
    setuptools = _pyproject()["tool"]["setuptools"]
    package_data = set(setuptools["package-data"]["vaft"])
    assert setuptools["include-package-data"] is False
    assert "machine_mapping/vest.yaml" in package_data
    assert ".hscfg.example" in package_data
    assert "data/geometry/Coil_info.mat" in package_data
    assert (
        "data/geometry/VEST_DiscretizedCoilGeometry_Full_ver_1906.mat" in package_data
    )
    assert (
        "data/geometry/VEST_DiscretizedCoilGeometry_Full_ver_2507.mat" in package_data
    )
    assert "data/geometry/VEST_em_coupling_pf_versions.npz" in package_data
    assert "data/geometry/VEST_passive_wall_2409.npz" in package_data
    assert "data/efit/*" not in package_data
    assert "data/imas/*.nc" not in package_data
    assert "data/legacy/*.csv" not in package_data
    assert "data/legacy/sxr_te_ratio_be_al.csv" in package_data
    assert "data/legacy/langmuir_probe_positions.csv" in package_data
    assert "data/legacy/*.gz" not in package_data
    assert "data/legacy/*.h5" not in package_data
    assert "data/legacy/*.mat" not in package_data
    assert "data/omas/*.json" not in package_data
    assert "data/samples/*/manifest.yaml" in package_data
    # a Release asset (#2331): the build hook writes the wheel_samples projection there
    assert "data/samples/39915/omas.json.gz" not in package_data
    # the IMAS netCDF twin of the same product is repository-only (0.8.0)
    assert "data/samples/39915/imas.nc" not in package_data
    assert "data/samples/39915/source/*" not in package_data
    assert "data/samples/41524/imas.nc" not in package_data
    assert "data/samples/41672/imas.nc" not in package_data
    assert "data/samples/48224/omas.json.gz" not in package_data
    assert "data/samples/45531/omas.json.gz" not in package_data
    assert "data/samples/40600/omas.json.gz" not in package_data
    assert not any(entry.startswith("data/kineticEfit") for entry in package_data)
    assert "data/geometry/VEST_static_geometry.json.gz" in package_data
    # Retired into the vest.yaml sensor registry.
    assert "data/geometry/*.yaml" not in package_data
    assert not (ROOT / "vaft" / ".hscfg").exists()
    setup_py = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert "wheel_samples" in setup_py
    assert "build_py" in setup_py

    example = (ROOT / "vaft" / ".hscfg.example").read_text(encoding="utf-8")
    assert "your_username" in example
    assert "reader\n" not in example


def test_sdist_manifest_uses_the_same_data_allowlist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "prune vaft/data" in manifest
    assert "prune test" in manifest
    assert "global-exclude *.py[cod]" in manifest
    assert "global-exclude ._*" in manifest
    assert "include vaft/data/geometry/Coil_info.mat" in manifest
    assert (
        "include vaft/data/geometry/VEST_DiscretizedCoilGeometry_Full_ver_1906.mat"
        in manifest
    )
    assert (
        "include vaft/data/geometry/VEST_DiscretizedCoilGeometry_Full_ver_2507.mat"
        in manifest
    )
    assert "include vaft/data/geometry/VEST_em_coupling_pf_versions.npz" in manifest
    assert "include vaft/data/geometry/VEST_passive_wall_2409.npz" in manifest
    # The equilibrium magnetics YAMLs left vaft/data/geometry for the vest.yaml
    # sensor registry; nothing else there is YAML, so nothing ships one.
    assert "include vaft/data/geometry/*.yaml" not in manifest
    assert "include vaft/data/geometry/*.csv" in manifest
    assert "include vaft/data/gpec/*.in" in manifest
    assert "include vaft/data/gpec/*.dat" in manifest
    assert "include vaft/data/legacy/*.txt" in manifest
    assert "include vaft/data/legacy/*.yaml" in manifest
    assert "include vaft/data/legacy/langmuir_probe_positions.csv" in manifest
    assert "include vaft/data/samples/*/manifest.yaml" in manifest
    assert "include vaft/data/samples/39915/omas.json.gz" not in manifest  # #2331
    assert "include vaft/data/samples/39915/imas.nc" not in manifest
    assert "include vaft/data/wheel_samples/39915/manifest.yaml" in manifest
    assert "include vaft/data/wheel_samples/39915/omas.json.gz" in manifest
    # the hook no longer reads the compact IMAS twin, so the sdist drops it (0.8.0)
    assert "include vaft/data/wheel_samples/39915/imas.nc" not in manifest
    assert "include vaft/data/geometry/VEST_static_geometry.json.gz" in manifest


def test_vest_yaml_has_canonical_top_level_diagnostic_structure():
    content = yaml.safe_load(
        (ROOT / "vaft" / "machine_mapping" / "vest.yaml").read_text(encoding="utf-8")
    )
    defaults = content[0]

    # The placeholder 0.magnetics block (one fictitious loop) was removed with
    # the sensor registry; the 75 sensors live under diagnostics.
    assert "magnetics" not in defaults
    sensors = defaults["diagnostics"]["equilibrium_magnetics"]["sensors"]["records"]
    assert len(sensors) == 75
    assert {
        "pf_active",
        "tf",
        "barometry",
        "spectrometer_uv",
        "halo_current",
    } <= set(defaults)
    assert "barometry" not in defaults["pf_active"]
    assert "spectrometer_uv" not in defaults["pf_active"]
    assert "limiter_monitor" not in defaults["pf_active"]
    assert set(defaults["tf"]) == {0}
    assert defaults["halo_current"]["limiter_monitor"]["channels"][0]["field"] == 216

    assert content[20259]["pf_active"]["channel"][0]["gain"] == -50000


def test_legacy_seaborn_style_module_imports_with_supported_matplotlib():
    path = ROOT / "workflow" / "automatic_pipeline_3_data_summary" / "efit_analysis.py"
    spec = importlib.util.spec_from_file_location("issue45_efit_analysis", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)


def test_empty_equilibrium_workflow_placeholder_was_removed():
    path = (
        ROOT
        / "workflow"
        / "automatic_pipeline_2_corrective_data_update"
        / "update_equilibrium.py"
    )
    assert not path.exists()


def test_wheel_sample_carries_the_same_conventions_as_the_checkout_sample():
    """The swapped-in wheel sample must not drift from the mapping code.

    ``setup.py`` replaces ``vaft/data/samples/39915`` with the compact
    ``vaft/data/wheel_samples/39915`` in every build, so that copy -- not the
    checkout one -- is what users install. Regenerating the checkout sample
    without regenerating the wheel variant therefore ships conventions the
    library itself no longer writes: v0.6.0 published an IMPA
    ``b_field_tor_probe`` ``toroidal_angle`` of 0.0 (a radial sensor) while
    the mapper wrote pi/2.
    """
    import gzip
    import json

    from vaft.machine_mapping.impa import IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE
    from vaft.machine_mapping.magnetics import POLOIDAL_ANGLE

    wheel_sample = ROOT / "vaft" / "data" / "wheel_samples" / "39915" / "omas.json.gz"
    with gzip.open(wheel_sample, "rt") as handle:
        ods = json.load(handle)

    magnetics = ods["magnetics"]

    poloidal = {
        round(float(probe["poloidal_angle"]), 9)
        for probe in magnetics["b_field_pol_probe"]
        if "poloidal_angle" in probe
    }
    assert poloidal == {round(float(POLOIDAL_ANGLE), 9)}

    # IMPA, the only b_field_tor_probe family, is its own stage, so
    # the regenerated sample may carry none; any it does carry must face
    # toroidally.
    toroidal = {
        round(float(probe["toroidal_angle"]), 9)
        for probe in magnetics.get("b_field_tor_probe", [])
        if "toroidal_angle" in probe
    }
    assert toroidal <= {round(float(IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE), 9)}
    # and no poloidal probe carries a toroidal_angle at all
    assert not any("toroidal_angle" in probe for probe in magnetics["b_field_pol_probe"])


def test_verify_dist_requires_the_runtime_data_outside_vaft_data(tmp_path):
    """cold review 0.8.0 execution-backend F3: ``_allowed_data_file`` only
    inspects ``vaft/data/``, so a wheel lacking the NICE parameters, the NICE
    compatibility header or the diagram template passed every other check."""
    import zipfile

    import verify_dist

    outside = {
        "vaft/code/nice/vest_reference_param.xml",
        "vaft/code/nice/upstream_compat.h",
        "vaft/diagram/templates/standalone.tex",
        # cold review 0.8.0 plot-gui-packaging F5: image_path() raises at render time without it
        "vaft/diagram/images/vest_machine.jpg",
    }
    assert outside <= verify_dist.REQUIRED_FILES
    for name in sorted(outside):
        assert (ROOT / name).is_file(), name
    package_data = _pyproject()["tool"]["setuptools"]["package-data"]["vaft"]
    assert {"code/nice/*.xml", "code/nice/*.h", "diagram/templates/*.tex", "diagram/images/*.jpg"} <= set(package_data)

    def wheel(without: str) -> Path:
        path = tmp_path / f"vaft-0.0-{abs(hash(without))}-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            # every real wheel also holds the 39915 projection the build hook writes (#2331)
            for name in sorted((verify_dist.REQUIRED_FILES | {"vaft/data/samples/39915/omas.json.gz"}) - {without}):
                archive.writestr(name, "x")
        return path

    verify_dist._verify_distribution(wheel(without=""))
    for name in sorted(outside):
        with pytest.raises(ValueError, match=name):
            verify_dist._verify_distribution(wheel(without=name))
