"""The equilibrium-state table of the multi-machine operational-space notebook."""

from __future__ import annotations

import ast
import copy
import functools
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import vaft
from vaft.diagram._op_space import get_projection, list_projections
from vaft.omas import (EQUILIBRIUM_STATE_UNITS, POLOIDAL_FIELD_COLUMNS, equilibrium_state_rows, equilibrium_state_table,
                       usable_rows)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NEW_NOTEBOOK = NOTEBOOKS / "multi_machine_operation_space_database.ipynb"

#: build_efit_base.py's column names for the quantities the adapter names by registry identity.
_ATLAS_NAMES = {"plasma_current": "plasma_current_ma", "minor_radius": "minor_radius_m",
                "major_radius": "major_radius_geo_m", "b0": "b0_t", "reference_major_radius": "r_reference_m"}


@pytest.fixture(scope="module")
def vest_ods():
    return vaft.omas.load(vaft.data.sample(39915, representation="imas"))


@pytest.fixture(scope="module")
def vest_rows(vest_ods):
    return equilibrium_state_rows(vest_ods, {"machine": "VEST", "machine_class": "spherical_tokamak"})


def _atlas_base():
    path = ROOT / "workflow" / "operational_space_atlas" / "build_efit_base.py"
    spec = importlib.util.spec_from_file_location("build_efit_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _code(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")


def test_every_slice_has_a_row_and_a_missing_input_costs_only_its_columns(vest_rows):
    """The packaged sample's last slice has no boundary: its shape columns are NaN with the reason, not a lost row."""
    assert [r["time_index"] for r in vest_rows] == list(range(9))
    assert [r["state_status"] for r in vest_rows] == ["valid"] * 9
    assert all(r["state_notes"] == "" for r in vest_rows[:8])
    last = vest_rows[-1]
    assert "boundary.outline" in last["state_notes"] and last["update_routine_status"] == "skipped"
    assert math.isnan(last["edge_safety_factor_95"]) and math.isnan(last["internal_inductance_li3"])
    assert all(r["machine"] == "VEST" and r["machine_class"] == "spherical_tokamak" for r in vest_rows)
    assert all(r["cocos_target"] == 11 and r["cocos_source"] == 11 for r in vest_rows[:8])
    assert all("ambiguous" in r["cocos_status"] for r in vest_rows[:8])   # an ambiguity is said, not hidden


def test_vest_slices_give_the_atlas_base_table_numbers(vest_ods, vest_rows):
    """Same derivation as workflow/operational_space_atlas/build_efit_base.py, to rounding."""
    atlas = _atlas_base()
    compared = 0
    for row in vest_rows[:8]:
        reference = atlas._row(vest_ods, row["time_s"])
        assert reference["base_status"] == "valid"
        for column, value in reference.items():
            name = {v: k for k, v in _ATLAS_NAMES.items()}.get(column, column)
            if name in EQUILIBRIUM_STATE_UNITS and isinstance(value, float):
                np.testing.assert_allclose(row[name], value, rtol=1e-12, err_msg=f"{column} at {row['time_s']}")
                compared += 1
        assert row["li_beta_source"] == reference["li_beta_source"]
        assert row["li_beta_crosscheck"] == reference["li_beta_crosscheck"]
    assert compared >= 8 * 15


def test_table_units_are_the_projection_axis_units():
    """Every projection axis the table supplies is declared in the axis unit, so the renderer draws its boundary."""
    supplied = 0
    for key in list_projections():
        p = get_projection(key)
        for q in (p.x, p.y):
            if q.name in EQUILIBRIUM_STATE_UNITS:
                assert EQUILIBRIUM_STATE_UNITS[q.name] == q.unit, (key, q.name)
                supplied += 1
    assert supplied >= 18


def test_table_is_one_frame_with_units_and_provenance(vest_ods):
    table = equilibrium_state_table([(vest_ods, {"machine": "VEST", "time_indices": [0, 3]})])
    assert list(table["time_index"]) == [0, 3]
    assert "time_indices" not in table.columns
    assert table.attrs["units"] == EQUILIBRIUM_STATE_UNITS
    assert list(table.columns[:4]) == ["machine", "machine_class", "dataset_source", "dataset_type"]
    assert table["edge_safety_factor_95"].dtype.kind == "f"
    assert (table["edge_safety_factor_95"] > 0).all()   # a magnitude after COCOS 11


def test_asserted_cocos_is_recorded_and_held_to_amperes_law(vest_ods):
    (row,) = equilibrium_state_rows(vest_ods, {"machine": "VEST"}, time_indices=[0], cocos=11)
    assert row["cocos_status"] == "asserted" and row["cocos_source"] == 11 and row["state_status"] == "valid"
    (wrong,) = equilibrium_state_rows(vest_ods, {"machine": "VEST"}, time_indices=[0], cocos=1)
    assert wrong["state_status"] == "flux_conflict" and "COCOS 1 is asserted" in wrong["state_reason"]


def test_a_psi_map_that_fails_amperes_law_is_not_a_state(vest_ods, vest_rows):
    """A slice whose psi is 2 pi off its family (the TCV g-file case) is reported, with its values kept."""
    ods = copy.deepcopy(vest_ods)
    ods["equilibrium.time_slice.2.profiles_2d.0.psi"] = ods["equilibrium.time_slice.2.profiles_2d.0.psi"] * 2 * math.pi
    rows = equilibrium_state_rows(ods, {"machine": "VEST"}, time_indices=[1, 2])
    assert [r["state_status"] for r in rows] == ["valid", "flux_conflict"]
    assert "Ampere" in rows[1]["state_reason"] or "disagree" in rows[1]["state_reason"]
    assert rows[1]["internal_inductance_li3"] > 5 * vest_rows[2]["internal_inductance_li3"]


def test_a_slice_without_a_cocos_keeps_its_convention_free_columns(vest_ods, vest_rows, monkeypatch):
    """No declared COCOS and no q profile (the DIII-D and MAST adapters): the shape and |I_p| stay, the
    poloidal-field columns are left out (#2285)."""
    monkeypatch.setattr("vaft.omas.general.ods_cocos", lambda ods: None)
    ods = copy.deepcopy(vest_ods)
    del ods["equilibrium.time_slice.1.profiles_1d.q"]
    (row,) = equilibrium_state_rows(ods, {"machine": "VEST"}, time_indices=[1])
    assert row["state_status"] == "cocos_unidentified" and row["cocos_source"] is None
    assert row["cocos_target"] is None and "COCOS" in row["state_reason"]
    for name in ("plasma_current", "elongation", "triangularity", "minor_radius", "b0", "kink_safety_factor_elliptic"):
        assert row[name] == pytest.approx(vest_rows[1][name], rel=1e-9), name
    for name in ("toroidal_beta", "normalized_beta", "normalized_shafranov_shift", "area_elongation"):
        assert row[name] == pytest.approx(vest_rows[1][name], rel=1e-6), name   # pressure and shape need no COCOS
    assert all(math.isnan(row[name]) for name in POLOIDAL_FIELD_COLUMNS)
    assert row["cocos_status"].startswith("unidentified") and row["li_beta_crosscheck"] == "unavailable"
    assert "COCOS unidentified" in row["state_notes"]


def test_usable_rows_keeps_poloidal_field_columns_to_states():
    import pandas as pd

    table = pd.DataFrame({"state_status": ["valid", "flux_conflict", "cocos_unidentified", "failed"]})
    assert list(usable_rows(table, ["elongation", "plasma_current"])) == [True, True, True, False]
    for name in POLOIDAL_FIELD_COLUMNS:
        assert list(usable_rows(table, ["normalized_beta", name])) == [True, False, False, False]
        assert list(usable_rows(table, name)) == [True, False, False, False]   # one column, not its characters
    assert list(usable_rows(table, "elongation")) == [True, True, True, False]


def test_a_source_without_an_equilibrium_keeps_one_failed_row():
    from omas import ODS

    (row,) = equilibrium_state_rows(ODS(), {"machine": "none"})
    assert row["state_status"] == "failed" and row["machine"] == "none"


def test_confinement_notebook_was_renamed_and_every_reference_follows():
    assert (NOTEBOOKS / "multi_machine_confinement_database.ipynb").is_file()
    assert not (NOTEBOOKS / "multi_machine_database_comparison.ipynb").exists()
    for path in (NOTEBOOKS / "README.md", ROOT / "docs" / "_guide" / "Examples.md"):
        text = path.read_text(encoding="utf-8")
        assert "multi_machine_database_comparison" not in text, path
        assert "multi_machine_confinement_database.ipynb" in text, path
        assert "multi_machine_operation_space_database.ipynb" in text, path


def test_operation_space_notebook_uses_the_comparison_notebooks_sources():
    """One source set for both public-equilibrium notebooks, without a dataset registry."""
    def defaults(path):
        """The ``*_url`` strings a notebook assigns, evaluated (``FUSE + "..."`` and implicit concatenation)."""
        source = "\n".join(line for line in _code(path).splitlines() if not line.lstrip().startswith("%"))
        names, found = {}, {}

        def value(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.Name):
                return names.get(node.id)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                left, right = value(node.left), value(node.right)
                return left + right if left is not None and right is not None else None
            return None

        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                names[node.targets[0].id] = value(node.value)
                if node.targets[0].id.endswith("_url"):
                    found[node.targets[0].id] = names[node.targets[0].id]
        return found

    comparison_path = NOTEBOOKS / "multiple_tokamak_comparison.ipynb"
    comparison, operation = defaults(comparison_path), defaults(NEW_NOTEBOOK)
    # licence-verified devices come from the public loader (#2285), the same set in both
    for path in (comparison_path, NEW_NOTEBOOK):
        code = _code(path)
        assert "load_public_equilibrium(" in code and "PUBLIC_DEVICES = PUBLIC_EQUILIBRIUM_DEVICES" in code
        # no unpinned upstream URL and no FUSE sample the library already replaces
        assert "/master/" not in code and "/main/" not in code
        for retired in ("D3D_eq_ods.json", "ITER_equilibrium_ods.json", "sparc_1593", "65402_t1"):
            assert retired not in code, (path.name, retired)
    # JET and MAST-U: the same commit-pinned FUSE samples and hashes in both
    assert set(comparison) == set(operation) == {"jet_url", "mastu_url"}
    for name in ("jet_url", "mastu_url"):
        assert comparison[name] == operation[name] and "/FUSE.jl/" in comparison[name], name
    hashes = [re.findall(r'"([0-9a-f]{64})"', _code(path)) for path in (comparison_path, NEW_NOTEBOOK)]
    assert hashes[0] == hashes[1] and len(hashes[0]) == 2
    # the unverified rows never reach an exported figure: the FUSE branch tags them, and the export
    # path renders the filtered table and filtered trajectories, never the page's
    code = _code(NEW_NOTEBOOK)
    assert 'fmt, licence, verified = "ODS JSON (FUSE.jl)", "not established", False' in code
    assert '"licence_verified": verified' in code
    assert 'kept = table[~table["licence_verified"].eq(False)]' in code
    assert "_render(exported, key, title, EXPORT_FORMAT, calibration, marker, **export_kw)" in code
    assert 'export_kw["trajectories"] = ' in code
    assert "EXPORT_FORMAT, calibration, marker, **kw)" not in code


def test_operation_space_notebook_discovers_projections_and_restates_no_boundary():
    code = _code(NEW_NOTEBOOK)
    assert "list_projections()" in code and "operational_space_population(" in code
    assert "equilibrium_state_table(" in code
    assert "plot_stability_limit" not in code   # the legacy workflow is history, not a source
    # no registered coefficient is restated: compare every numeric literal of the code with every coefficient
    from vaft.formula import boundaries as B

    literals = {node.value for node in ast.walk(ast.parse("\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("%"))))
        if isinstance(node, ast.Constant) and isinstance(node.value, float)}
    coefficients = {key: entry.coefficient for key in B.list_boundaries()
                    for entry in [B.get_boundary(key)] if getattr(entry, "coefficient", None) not in (None, 0.0, 1.0, 2.0)}
    restated = {key: c for key, c in coefficients.items() for v in literals if math.isclose(v, c, rel_tol=0.02)}
    assert coefficients and not restated, restated


def test_operation_space_notebook_displays_at_screen_size_and_exports_print_sizes_only():
    """Inline output uses the screen preset; a journal preset is only an export."""
    code = _code(NEW_NOTEBOOK)
    assert "figure.dpi" not in code                      # no notebook-global raster override
    assert 'FORMAT, THEME = "screen"' in code
    assert 'EXPORT_FORMAT = "double_column"' in code and "VAFT_FIGURE_EXPORT_DIR" in code
    assert 'fontsize="x-small"' not in code               # presentation-owned text follows the active format
    assert 'rc()["legend.fontsize"]' in code


def test_operation_space_notebook_draws_the_pr08_population_with_declared_conventions():
    code = _code(NEW_NOTEBOOK)
    assert "fetch_pr08_population()" in code and "pr08_mhd_state_table(" in code
    assert 'attrs.get("conventions"' in code                  # one population only where both tables agree
    assert "projection_coverage(P)" in code


def _stretched(x: np.ndarray, s: float) -> np.ndarray:
    """The same extent and point count as ``x``, tanh-clustered towards both ends."""
    u = np.linspace(-1.0, 1.0, x.size)
    w = np.tanh(s * u) / np.tanh(s)
    return x[0] + (w + 1.0) / 2.0 * (x[-1] - x[0])


@pytest.mark.parametrize("stretch", [0.5, 1.0, 1.5])
def test_bp2_volume_integral_does_not_assume_a_uniform_grid(vest_ods, stretch):
    # The cell volume used the first spacing everywhere, so a DD-legal non-equispaced
    # profiles_2d grid gave x0.675 / x0.235 / x0.052 of the integral and
    # internal_inductance_li3 = 0.13 instead of 0.55 when the DD routine is withheld
    # (cold review 0.8.0 delta-absorb-18 stability-opspace F4).
    from scipy.interpolate import RectBivariateSpline

    from vaft.omas.equilibrium_state import _bp2_volume_integral

    k = 0
    grid = f"equilibrium.time_slice.{k}.profiles_2d.0"
    r = np.asarray(vest_ods[f"{grid}.grid.dim1"], dtype=float)
    z = np.asarray(vest_ods[f"{grid}.grid.dim2"], dtype=float)
    psi = np.asarray(vest_ods[f"{grid}.psi"], dtype=float)
    assert np.ptp(np.diff(r)) < 1e-9 and np.ptp(np.diff(z)) < 1e-9   # the packaged sample is uniform
    reference = _bp2_volume_integral(vest_ods, k)
    atlas = _atlas_base()
    assert atlas._bp2_volume_integral(vest_ods, k) == pytest.approx(reference, rel=1e-6)

    work = copy.deepcopy(vest_ods)
    rn, zn = _stretched(r, stretch), _stretched(z, stretch)
    work[f"{grid}.grid.dim1"] = rn
    work[f"{grid}.grid.dim2"] = zn
    work[f"{grid}.psi"] = RectBivariateSpline(r, z, psi, kx=3, ky=3)(rn, zn)
    assert (rn[1] - rn[0]) < 0.9 * (r[1] - r[0])   # the first cell really is narrower
    for integral in (_bp2_volume_integral, atlas._bp2_volume_integral):
        assert integral(work, k) == pytest.approx(reference, rel=0.02), integral.__module__


def test_uniform_grid_integral_is_unchanged_by_the_per_cell_widths(vest_ods):
    # On the uniform packaged grid np.gradient of the coordinates is the constant spacing,
    # so the table numbers do not move (same finding, the "unchanged" half).
    from vaft.omas.equilibrium_state import _bp2_volume_integral

    k = 0
    grid = f"equilibrium.time_slice.{k}.profiles_2d.0"
    r = np.asarray(vest_ods[f"{grid}.grid.dim1"], dtype=float)
    z = np.asarray(vest_ods[f"{grid}.grid.dim2"], dtype=float)
    psi = np.asarray(vest_ods[f"{grid}.psi"], dtype=float)
    from matplotlib.path import Path as _Path

    from vaft.data.eqdsk import ods_psi_to_wb_per_radian_factor

    ts = f"equilibrium.time_slice.{k}"
    dpsi_dr, dpsi_dz = np.gradient(psi * ods_psi_to_wb_per_radian_factor(vest_ods), r, z, edge_order=2)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    outline = np.c_[np.asarray(vest_ods[f"{ts}.boundary.outline.r"]), np.asarray(vest_ods[f"{ts}.boundary.outline.z"])]
    inside = _Path(outline).contains_points(np.c_[rr.ravel(), zz.ravel()]).reshape(rr.shape)
    uniform = float(np.sum((dpsi_dr**2 + dpsi_dz**2) / rr**2 * 2.0 * np.pi * rr * (r[1] - r[0]) * (z[1] - z[0]) * inside))
    assert _bp2_volume_integral(vest_ods, k) == pytest.approx(uniform, rel=1e-6)


def test_table_declares_the_b0_at_r_ref_convention_of_its_normalized_current(vest_ods):
    # The field-normalized columns use b0 at the DD reference radius, the PR08 table B at
    # the geometric radius; both tables now say so in attrs["conventions"]
    # (cold review 0.8.0 delta-absorb-18 stability-opspace F2).
    from vaft.omas.equilibrium_state import EQUILIBRIUM_STATE_CONVENTIONS

    table = equilibrium_state_table([(vest_ods, {"machine": "VEST", "time_indices": [0, 3]})])
    assert table.attrs["conventions"] == EQUILIBRIUM_STATE_CONVENTIONS
    for column in ("normalized_current", "normalized_beta"):
        assert "b0" in table.attrs["conventions"][column]["b_field_definition"]
        assert "reference" in table.attrs["conventions"][column]["radius_reference"]
    assert "geometric" in table.attrs["conventions"]["toroidal_field"]["radius_reference"]
    row = table.iloc[0]
    assert row["normalized_current"] == pytest.approx(row["plasma_current"] / (row["minor_radius"] * row["b0"]))


def _registry_strings_in_outputs(path: Path) -> list:
    """(cell index, boundary key, 'calibrated on (registry)' value) from every committed output table."""
    import re

    from vaft.formula import boundaries as B

    keys = set(B.list_boundaries())
    header = "calibrated on (registry)"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    found = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        texts = []
        for output in cell.get("outputs", []):
            texts.append("".join(output.get("text", [])))
            texts.append("".join(output.get("data", {}).get("text/plain", [])))
        for text in texts:
            span = None
            for line in text.splitlines():
                if not line.strip():
                    continue
                if line[0].isspace():
                    # a header line (the index column is blank); a wrapped frame starts a new block
                    # with a new header. pandas right-aligns every column: the value ends where the
                    # header ends and starts after the previous header ends.
                    if header in line:
                        start = line.index(header)
                        before = list(re.finditer(r"\S+(?: \S+)*", line[:start]))
                        span = (before[-1].end() if before else 0, start + len(header))
                    else:
                        span = None
                    continue
                token = line.split(None, 1)[0]
                if span and token in keys:
                    found.append((index, token, line[span[0]:span[1]].strip()))
    return found


def _quotes_the_registry(value: str, declared: str) -> bool:
    declared = declared or "not stated"
    return declared.startswith(value[:-3]) if value.endswith("...") else value == declared


def test_notebook_outputs_quote_the_registry_as_shipped():
    # The registry declares the Freidberg kink limits and the ITER-1991 q95 guideline for
    # conventional aspect ratio, which puts VEST (A = 1.43) OUTSIDE on their ST panels;
    # the committed outputs of cells 27, 31, 35, 37 still showed the older strings and
    # UNASSESSED (cold review 0.8.0 delta-absorb-18 stability-opspace F1).
    from vaft.formula import boundaries as B

    for key in ("freidberg_2008_kink_qstar", "freidberg_2008_kink_current"):
        assert B.get_boundary(key).applicability.machine_class == \
            "conventional-aspect-ratio tokamak, elongated elliptical cross-section"
    for key in ("iter_1991_q95_estimate_min", "iter_1991_q95_current"):
        assert B.get_boundary(key).applicability.machine_class == "conventional-aspect-ratio tokamak"
    found = _registry_strings_in_outputs(NEW_NOTEBOOK)
    stale = sorted({(cell, key, value) for cell, key, value in found
                    if not _quotes_the_registry(value, B.get_boundary(key).applicability.machine_class)})
    assert not stale, stale
    assert {key for _cell, key, _value in found} >= {"troyon", "menard_2004_qstar_min"}   # the scan read real tables


def test_both_state_tables_declare_the_radius_of_every_field_or_radius_dependent_column():
    """A plane may join the two populations only on matching radius_symbol; l_i(3) is R_ref here, R_geo in PR08."""
    from vaft.data.public.pr08_mhd_state import PR08_CONVENTIONS
    from vaft.omas.equilibrium_state import EQUILIBRIUM_STATE_CONVENTIONS

    assert set(EQUILIBRIUM_STATE_CONVENTIONS) == set(PR08_CONVENTIONS)
    for column in ("normalized_current", "normalized_beta", "toroidal_field", "internal_inductance_li3",
                   "inverse_cylindrical_q", "kink_safety_factor_elliptic", "kink_safety_factor_cylindrical",
                   "edge_safety_factor_95_estimate_iter", "edge_safety_factor_95_estimate_start"):
        assert EQUILIBRIUM_STATE_CONVENTIONS[column]["radius_symbol"] in ("R_ref", "R_geo"), column
        assert PR08_CONVENTIONS[column]["radius_symbol"] == "R_geo", column
    assert EQUILIBRIUM_STATE_CONVENTIONS["internal_inductance_li3"]["radius_symbol"] == "R_ref"
    assert EQUILIBRIUM_STATE_CONVENTIONS["toroidal_field"]["radius_symbol"] == "R_geo"
    code = _code(NEW_NOTEBOOK)
    assert '["radius_symbol"]' in code and "COMBINED" in code


# --- the VEST Tier A atlas as an equilibrium-state table -----------------------


@pytest.fixture(scope="module")
def _atlas_rows(vest_ods):
    """Build the atlas base table the build script would write for these slices, failures included."""
    import pandas as pd

    beb = _atlas_base()

    @functools.cache   # a raising slice is not cached and is retried each time
    def row_at(time):
        return beb._row(vest_ods, time)

    def build(rows, *, quality="good"):
        out = []
        for row in rows:
            try:
                raw = row_at(float(row["time_s"]))
            except Exception as error:   # build_efit_base.main records a raising slice as failed
                atlas = {"base_status": "failed", "base_reason": f"{type(error).__name__}: {error}"}
            else:
                # deepcopy: callers and the metadata below must not mutate the shared cached row
                atlas = copy.deepcopy(raw)
            atlas.update(shot=39915, time_efit_s=float(row["time_s"]), efit_lineage="magnetics", efit_quality=quality)
            out.append(atlas)
        return pd.DataFrame(out)

    return build


def test_the_atlas_table_reproduces_the_equilibrium_state_table(_atlas_rows, vest_rows):
    from vaft.omas import ATLAS_EXTRA_UNITS, atlas_state_table

    valid = [r for r in vest_rows if r["state_status"] == "valid"]
    table = atlas_state_table(_atlas_rows(valid))
    assert table.attrs["units"] == {**EQUILIBRIUM_STATE_UNITS, **ATLAS_EXTRA_UNITS}
    assert table.attrs["conventions"] == equilibrium_state_table([]).attrs["conventions"]
    compared = 0
    absent = {"triangularity_upper", "triangularity_lower", "normalized_shafranov_shift"}
    for row, (_, atlas) in zip(valid, table.iterrows()):
        if atlas["state_status"] != "valid":
            assert atlas["state_reason"]   # a slice the build script cannot read keeps its reason
            continue
        compared += 1
        assert atlas["shot"] == 39915 and atlas["time_s"] == row["time_s"] and atlas["efit_lineage"] == "magnetics"
        for name in EQUILIBRIUM_STATE_UNITS:
            if name in absent:
                assert math.isnan(atlas[name]), name
            elif np.isfinite(row[name]):
                assert atlas[name] == pytest.approx(row[name], rel=1e-9), name
            else:
                assert math.isnan(atlas[name]), name
    assert compared >= 5


def test_the_atlas_table_reads_the_csv_the_build_script_writes(_atlas_rows, vest_rows, tmp_path):
    from vaft.omas import atlas_state_table

    base = _atlas_rows([r for r in vest_rows if r["state_status"] == "valid"][:3])
    base.loc[2, ["base_status", "base_reason"]] = ["failed", "raised ValueError"]
    path = tmp_path / "efit_base.csv"
    base.to_csv(path, index=False)
    from_csv, in_memory = atlas_state_table(path), atlas_state_table(base)
    assert list(from_csv["state_status"]) == ["valid", "valid", "failed"]
    assert list(from_csv["state_reason"]) == ["", "", "raised ValueError"]   # a blank reason reads back as NaN
    for name in EQUILIBRIUM_STATE_UNITS:
        assert list(from_csv[name]) == pytest.approx(list(in_memory[name]), nan_ok=True), name


def test_the_atlas_table_keeps_failed_rows_and_refuses_another_table(_atlas_rows, vest_rows):
    import pandas as pd

    from vaft.omas import atlas_state_table

    base = _atlas_rows([r for r in vest_rows if r["state_status"] == "valid"][:2])
    base.loc[1, ["base_status", "base_reason"]] = ["product_changed", "product sha256 differs"]
    table = atlas_state_table(base)
    assert list(table["state_status"]) == ["valid", "product_changed"]
    assert table.loc[1, "state_reason"] == "product sha256 differs" and table.loc[0, "state_reason"] == ""
    assert "volume_beta" not in base or "volume_beta" in table.attrs["units"]
    # q is a magnitude whatever COCOS the atlas product stored it in, as in equilibrium_state_rows
    flipped = base.assign(edge_safety_factor_95=-base["edge_safety_factor_95"],
                          edge_safety_factor=-base["edge_safety_factor"])
    again = atlas_state_table(flipped)
    for name in ("edge_safety_factor_95", "edge_safety_factor"):
        assert list(again[name]) == pytest.approx(list(table[name])) and (again[name] > 0).all()
    # a value that is not a number is NaN and named in the notes, not silently dropped
    garbled = base.astype({"elongation": object})
    garbled.loc[0, "elongation"] = "n/a"
    noted = atlas_state_table(garbled)
    assert math.isnan(noted.loc[0, "elongation"]) and "elongation is not a number" in noted.loc[0, "state_notes"]
    with pytest.raises(KeyError, match="not an atlas base table"):
        atlas_state_table(pd.DataFrame({"shot": [1], "time_efit_s": [0.3]}))
