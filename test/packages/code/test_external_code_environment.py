"""External-code home conventions and compatibility lookup tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vaft.code import chease, efit, gacode, gpec, nubeam
from vaft.code.tes import runner as tes_runner
from vaft.code.tes.config import TESConfig

from external_code_stubs import write_launchable_stub, write_unlaunchable_file


_EXTERNAL_ENVIRONMENT = (
    "GPECHOME",
    "CHEASEHOME",
    "CHEASE",
    "CHEASE_EXEC_DIR",
    "EFITHOME",
    "EFIT",
    "TESHOME",
    "RTES",
    "NUBEAMHOME",
    # GACODE keeps its own root and platform variables; VAFT sets both from
    # $GACODEHOME rather than redefining them, and accepts GACODE_ROOT as a
    # compatibility fallback.
    "GACODEHOME",
    "GACODE_ROOT",
    "GACODE_PLATFORM",
    # The TGLF surrogate resolves model *artifacts*, not an executable, so it has
    # no entry in the layout tests below -- but it is an external-code root by the
    # same $XHOME convention and the autouse fixture must clear it, or a
    # developer's TurbulentTransport.jl checkout leaks into every test that
    # asserts nothing is configured.
    "TURBULENTTRANSPORTHOME",
    "TURBULENTTRANSPORT_ROOT",
    # The vaft-nn model registry: a checkout of published model metadata
    # and a cache of verified release assets -- external, like the codes above.
    "VAFT_NN_HOME",
    "VAFT_NN_CACHE",
    # TokaMaker (Open FUSION Toolkit) is imported in-process rather than run
    # as a $XHOME/bin binary; OFT_ROOTPATH points at a source build's install
    # prefix. OFT_LIBRARY_DIR / OFT_INSTALL_DIR belonged to a local OFT fork
    # and are read by neither VAFT nor upstream.
    "OFT_ROOTPATH",
)


@pytest.fixture(autouse=True)
def clear_external_code_environment(monkeypatch):
    for name in _EXTERNAL_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


def _executable(root: Path, relative_path: str) -> Path:
    return write_launchable_stub(root / relative_path)


def test_canonical_home_layouts_resolve_expected_executables(monkeypatch, tmp_path):
    gpec_executable = _executable(tmp_path / "gpec", "bin/dcon")
    chease_executable = _executable(tmp_path / "chease", "bin/chease")
    efit_executable = _executable(tmp_path / "efit", "bin/efit")
    tes_executable = _executable(tmp_path / "tes", "bin/rtes")
    nubeam_executable = _executable(tmp_path / "nubeam", "bin/nubeam_comp_exec")
    # GACODE is the one suite whose members each carry their own bin, so the
    # documented layout is <home>/neo/bin/neo rather than <home>/bin/neo.
    gacode_executable = _executable(tmp_path / "gacode", "neo/bin/neo")
    monkeypatch.setenv("GPECHOME", str(tmp_path / "gpec"))
    monkeypatch.setenv("CHEASEHOME", str(tmp_path / "chease"))
    monkeypatch.setenv("EFITHOME", str(tmp_path / "efit"))
    monkeypatch.setenv("TESHOME", str(tmp_path / "tes"))
    monkeypatch.setenv("NUBEAMHOME", str(tmp_path / "nubeam"))
    monkeypatch.setenv("GACODEHOME", str(tmp_path / "gacode"))

    assert gpec._executable(gpec.GPECSuiteConfig(), "dcon") == gpec_executable
    assert chease.find_chease_executable() == chease_executable
    assert efit.find_efit_executable() == efit_executable
    assert tes_runner._resolve_executable(TESConfig()) == str(tes_executable)
    assert nubeam.find_nubeam_executable() == nubeam_executable
    assert gacode.find_gacode_executable(gacode.GACODEConfig(), "neo") == gacode_executable


def test_invalid_home_is_not_masked_by_legacy_executable(monkeypatch, tmp_path):
    legacy_efit = _executable(tmp_path / "legacy", "efit")
    monkeypatch.setenv("EFITHOME", str(tmp_path / "uncompiled-efit"))
    monkeypatch.setenv("EFIT", str(legacy_efit))

    with pytest.raises(FileNotFoundError) as error:
        efit.find_efit_executable()

    message = str(error.value)
    assert "EFITHOME" in message
    assert str(tmp_path / "uncompiled-efit/bin/efit") in message
    assert "Compile or install EFIT" in message


@pytest.mark.parametrize(
    ("home_variable", "relative_path", "resolve"),
    [
        (
            "GPECHOME",
            "bin/dcon",
            lambda: gpec._executable(gpec.GPECSuiteConfig(), "dcon"),
        ),
        ("CHEASEHOME", "bin/chease", chease.find_chease_executable),
        ("EFITHOME", "bin/efit", efit.find_efit_executable),
        (
            "TESHOME",
            "bin/rtes",
            lambda: tes_runner._resolve_executable(TESConfig()),
        ),
        ("NUBEAMHOME", "bin/nubeam_comp_exec", nubeam.find_nubeam_executable),
        (
            "GACODEHOME",
            "neo/bin/neo",
            lambda: gacode.find_gacode_executable(gacode.GACODEConfig(), "neo"),
        ),
    ],
)
def test_each_adapter_reports_missing_home_executable(
    monkeypatch, tmp_path, home_variable, relative_path, resolve
):
    root = tmp_path / home_variable.lower()
    monkeypatch.setenv(home_variable, str(root))

    with pytest.raises(FileNotFoundError) as error:
        resolve()

    message = str(error.value)
    assert home_variable in message
    assert str(root / relative_path) in message
    assert "Compile or install" in message


def test_non_executable_home_binary_has_actionable_error(monkeypatch, tmp_path):
    # Runs on Windows too. The file has no launchable suffix and no PE
    # header, which is what `is_executable` reads there -- so the platform
    # that used to be exempt from this assertion is now covered by it.
    binary = write_unlaunchable_file(tmp_path / "chease/bin/chease")
    monkeypatch.setenv("CHEASEHOME", str(tmp_path / "chease"))

    with pytest.raises(PermissionError) as error:
        chease.find_chease_executable()

    message = str(error.value)
    assert "CHEASEHOME" in message
    assert str(binary) in message
    assert "not executable" in message


def test_legacy_variables_work_when_home_is_unset(monkeypatch, tmp_path):
    legacy_efit = _executable(tmp_path, "legacy/efit")
    legacy_chease = _executable(tmp_path, "legacy/chease")
    legacy_rtes = _executable(tmp_path, "legacy/rtes")
    monkeypatch.setenv("EFIT", str(legacy_efit))
    monkeypatch.setenv("CHEASE_EXEC_DIR", str(legacy_chease.parent))
    monkeypatch.setenv("RTES", str(legacy_rtes))

    assert efit.find_efit_executable() == legacy_efit
    assert chease.find_chease_executable() == legacy_chease
    assert tes_runner._resolve_executable(TESConfig()) == str(legacy_rtes)


def test_teshome_finds_the_source_tree_build(monkeypatch, tmp_path):
    # TES's Makefile builds rtes at TES/rtes; an unmodified build has no bin/
    built = _executable(tmp_path / "TESm", "TES/rtes")
    monkeypatch.setenv("TESHOME", str(tmp_path / "TESm"))
    monkeypatch.delenv("RTES", raising=False)

    assert tes_runner._resolve_executable(TESConfig()) == str(built)


def test_teshome_prefers_bin_over_the_source_tree(monkeypatch, tmp_path):
    installed = _executable(tmp_path / "TESm", "bin/rtes")
    _executable(tmp_path / "TESm", "TES/rtes")
    monkeypatch.setenv("TESHOME", str(tmp_path / "TESm"))

    assert tes_runner._resolve_executable(TESConfig()) == str(installed)


def test_rtes_applies_when_teshome_holds_no_binary(monkeypatch, tmp_path):
    legacy_rtes = _executable(tmp_path, "elsewhere/rtes")
    (tmp_path / "TESm").mkdir()
    monkeypatch.setenv("TESHOME", str(tmp_path / "TESm"))
    monkeypatch.setenv("RTES", str(legacy_rtes))

    assert tes_runner._resolve_executable(TESConfig()) == str(legacy_rtes)


def test_unconfigured_message_names_home_and_expected_layout():
    message = efit._efit_unconfigured_reason()

    assert "EFITHOME" in message
    assert "bin/efit" in message
    assert "$EFIT" in message


def test_initialization_notebook_documents_supported_names():
    notebook_path = (
        Path(__file__).resolve().parents[3]
        / "notebooks/initialize_external_fusion_codes.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    reference = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    for name in _EXTERNAL_ENVIRONMENT + ("VAFT_FILEDB_DIR",):
        assert f"`{name}`" in reference
