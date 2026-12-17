"""Regression tests for the #2596 storage control and cohort bookkeeping."""

import json
from pathlib import Path
import sys

import numpy as np
from omas import ODS
import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / "workflow/efit_numerics"
sys.path.insert(0, str(WORKFLOW))
try:
    from domain_grid import ROUTINE_DOMAIN, verify_table
    from qualify_resolution import downsample, nested_indices, store
    from resolution_compare import compare
    from resolution_domains import domain_candidates
finally:
    sys.path.remove(str(WORKFLOW))


def test_nested_control_and_hdf5_preserve_non_grid_data(tmp_path):
    ods = ODS(consistency_check=False)
    ods["equilibrium.time"] = np.array([0.318])
    item = ods["equilibrium.time_slice.0"]
    item["time"] = 0.318
    item["profiles_1d.psi"] = np.arange(129.0)
    item["boundary.outline.r"] = np.array([0.2, 0.3, 0.2])
    item["global_quantities.ip"] = 80000.0
    grid = item["profiles_2d.0"]
    grid["grid_type.index"] = 1
    grid["grid.dim1"] = np.linspace(0.05, 1.20, 129)
    grid["grid.dim2"] = np.linspace(-1.50, 1.50, 129)
    grid["psi"] = np.arange(129**2, dtype=float).reshape(129, 129)

    for shape, step in (((65, 129), 1), ((65, 65), 2)):
        sampled = downsample(ods, shape)
        row = sampled["equilibrium.time_slice.0"]
        np.testing.assert_array_equal(row["profiles_2d.0.psi"], grid["psi"][::2, ::step])
        np.testing.assert_array_equal(row["profiles_1d.psi"], item["profiles_1d.psi"])
        np.testing.assert_array_equal(row["boundary.outline.r"], item["boundary.outline.r"])
        assert row["global_quantities.ip"] == item["global_quantities.ip"]
        assert store(sampled, tmp_path / f"{step}.h5")["bytes"] > 0

    assert grid["psi"].shape == (129, 129)
    with pytest.raises(ValueError, match="not nested"):
        nested_indices(129, 64)


def test_same_grid_wrong_domain_is_rejected(tmp_path):
    fields = dict(zip(("rleft", "rright", "zbotto", "ztop"), ROUTINE_DOMAIN))
    efund = {"config": {"grid": {"nw": 65, "nh": 129, **fields}}}
    (tmp_path / "efund_table_manifest.json").write_text(json.dumps({"efund": efund}))
    (tmp_path / "ec65129.ddd").touch()
    verify_table(tmp_path, {"grid": (65, 129), "domain": ROUTINE_DOMAIN})
    with pytest.raises(ValueError, match="table box"):
        verify_table(tmp_path, {"grid": (65, 129), "domain": (0.05, 1.199999, -1.5, 1.5)})


def test_missing_slice_remains_in_denominator():
    row = dict(
        time=0.318, overall_status="usable", runtime_ok=True, output_ok=True,
        numerical_ok=True, physical_ok=True,
    )
    report = {"requested_ms": [318, 321], "run": {"slices": [], "seconds": 1}, "products": {}}
    summary = compare(
        {**report, "slice_statuses": [row]}, {**report, "slice_statuses": []},
        Path("unused"), Path("unused"), "65x129",
    )
    assert summary["requested"] == 2
    assert summary["candidate_status"] == {"missing": 2}
    assert summary["new_unusable_ms"] == [318]


def test_domain_search_keeps_all_four_bounds_independent():
    outline = ([0.105, 0.761, 0.761, 0.105], [-1.185, -1.185, 1.185, 1.185])
    rows = domain_candidates((65, 129), outline, [(0.3, 0.0), (0.5, 1.26)])
    assert len(rows) == 81
    assert len({tuple(row["box"]) for row in rows}) == 81
    assert rows[0]["geometric_rejections"] == []
    assert any("reference_axis_or_separatrix_within_two_cells" in row["geometric_rejections"] for row in rows)
