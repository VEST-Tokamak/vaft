"""Offline contracts for the adapter's source profile diagnostics."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vaft.code.tokamaker.profiles import TokaMakerProfiles, source_profile_diagnostics


@pytest.fixture
def profiles():
    return TokaMakerProfiles(
        psi_n=np.array([0.0, 0.125, 0.7, 1.0]),
        pprime=np.array([1.0, 0.75, 0.25, 0.0]),
        ffprime=np.array([0.0, -1.0, 0.5, 0.0]),
        axis_pressure_Pa=24.0,
        edge_pressure_Pa=3.0,
        ip_A=12000.0,
    )


@pytest.fixture
def solver(profiles):
    solver = Mock()
    solver.get_profiles.return_value = [
        profiles.psi_n.copy(),
        np.array([-2.0, -3.0, -4.0, -5.0]),
        np.array([0.0, 2.0, -0.75, 0.0]),
        np.array([24.0, 18.0, 7.0, 0.0]),
        np.array([8.0, 6.0, 2.0, 0.0]),
    ]
    return solver


@pytest.mark.parametrize("path", ["tables", "legacy", 0, 1])
@pytest.mark.parametrize(
    "grid",
    [
        pytest.param([0.0, 2**-54, 0.5, 1.0], id="reversed-endpoint"),
        pytest.param([0.0, 0.125, np.nextafter(0.125, 1.0), 1.0], id="reversed-interior"),
        pytest.param([0.0, 0.5, 0.5, 1.0], id="public-duplicate"),
        pytest.param([0.0, 0.75, 0.5, 1.0], id="public-decreasing"),
    ],
)
def test_reject_unresolved_grid_before_solver_use(profiles, solver, grid, path):
    profiles.psi_n[:] = grid
    if path in (0, 1):
        solver.psi_convention = path
    with pytest.raises(ValueError, match="psi_n.*float64"):
        if path == "tables":
            profiles.solver_tables()
        else:
            source_profile_diagnostics(solver, profiles)
    solver.get_profiles.assert_not_called()
    np.testing.assert_array_equal(profiles.psi_n, grid)


@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize(
    "grid",
    [
        [0.0, 2**-53, 0.1, 1.0],  # 0.1 need not round-trip through the reversal.
        [0.0, 0.5, np.nextafter(0.5, 1.0), 1.0],
    ],
)
def test_preserve_resolvable_close_samples(profiles, solver, grid, convention):
    profiles.psi_n[:] = grid
    tables = profiles.solver_tables()
    for name in ("pp_prof", "ffp_prof"):
        np.testing.assert_array_equal(tables[name]["x"], grid)

    solver.psi_convention = convention
    expected = np.array(grid) if convention == 0 else 1.0 - np.array(grid)
    solver.get_profiles.return_value[0] = expected
    diagnostics = source_profile_diagnostics(solver, profiles)
    np.testing.assert_array_equal(solver.get_profiles.call_args.args[0], expected)
    np.testing.assert_array_equal(diagnostics["psi_n"], grid)
    np.testing.assert_array_equal(profiles.psi_n, grid)


@pytest.mark.parametrize("dtype,step", [(np.float32, 2**-26), (np.float16, 2**-14)])
@pytest.mark.parametrize("convention", [0, 1])
def test_solver_and_diagnostics_use_checked_coordinates(profiles, solver, dtype, step, convention):
    grid = np.array([0.0, step, 0.5, 1.0], dtype=dtype)
    profiles = replace(profiles, psi_n=grid)
    expected = grid.astype(np.float64)
    # OFT reverses x in the supplied dtype, which would merge the first two knots.
    assert (1.0 - grid)[1] == 1.0
    tables = profiles.solver_tables()
    for name, derivative in (("pp_prof", profiles.pprime), ("ffp_prof", profiles.ffprime)):
        x = tables[name]["x"]
        assert x.dtype == np.float64 and x.flags.c_contiguous
        np.testing.assert_array_equal(x, expected)
        assert np.all(np.diff(1.0 - x) < 0)
        assert tables[name]["y"] is derivative

    solver.psi_convention = convention
    native = expected if convention == 0 else 1.0 - expected
    solver.get_profiles.return_value[0] = native
    reported = source_profile_diagnostics(solver, profiles)["psi_n"]
    np.testing.assert_array_equal(solver.get_profiles.call_args.args[0], native)
    assert reported.dtype == np.float64 and not np.shares_memory(reported, grid)
    np.testing.assert_array_equal(reported, expected)
    assert profiles.psi_n is grid and grid.dtype == dtype
    np.testing.assert_array_equal(grid, expected)


@pytest.mark.parametrize(
    "grid",
    [
        np.array(0.0),
        np.array([]),
        np.array([0.0]),
        np.array([[0.0], [0.125], [0.7], [1.0]]),
        np.array([0.0, 0.125, 0.7, np.inf]),
        np.array([0.0, np.nan, 0.7, 1.0]),
        np.array([0.0, 0.125 + 1j, 0.7, 1.0]),
        np.array(["0", "0.125", "0.7", "1"]),
        np.ma.array([0.0, 0.125, 0.7, 1.0], mask=[False, True, False, False]),
    ],
)
def test_reject_malformed_coordinates_before_solver_use(profiles, solver, grid):
    profiles = replace(profiles, psi_n=grid)
    with pytest.raises(ValueError, match="psi_n"):
        profiles.solver_tables()
    with pytest.raises(ValueError, match="psi_n"):
        source_profile_diagnostics(solver, profiles)
    solver.get_profiles.assert_not_called()


def test_nonuniform_grid_native_values_and_snapshot_lifetime(profiles, solver):
    diagnostics = source_profile_diagnostics(solver, profiles)
    solver.get_profiles.assert_called_once()
    (request,) = solver.get_profiles.call_args.args
    np.testing.assert_array_equal(request, profiles.psi_n)
    assert not np.shares_memory(request, profiles.psi_n)

    request.fill(-1)
    for buffer in solver.get_profiles.return_value:
        buffer.fill(-2)
    for table in (profiles.psi_n, profiles.pprime, profiles.ffprime):
        table.fill(-3)

    expected = {
        "psi_n": [0.0, 0.125, 0.7, 1.0],
        "requested_native_pprime": [1.0, 0.75, 0.25, 0.0],
        "requested_native_ffprime": [0.0, -1.0, 0.5, 0.0],
        "realized_native_pprime": [8.0, 6.0, 2.0, 0.0],
        "realized_native_ffprime": [0.0, -6.0, 3.0, 0.0],
        "realized_pressure_Pa": [24.0, 18.0, 7.0, 0.0],
        "target_relative_axis_pressure_Pa": 24.0,
        "target_edge_pressure_Pa": 3.0,
        "target_Ip_A": 12000.0,
    }
    assert diagnostics.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(diagnostics[name], value)


@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("active", [False, True])
def test_sample_physical_locations_in_native_convention(solver, convention, active):
    grid = np.array([0.0, 0.05, 0.23, 0.55, 0.81, 1.0])
    profiles = TokaMakerProfiles(grid.copy(), 1 - grid, grid - 0.5, 571.61277554)
    if active:
        solver.psi_convention = 1 - convention  # Stale parent after equilibrium creation.
        solver._tMaker_equil = SimpleNamespace(psi_convention=np.int64(convention))
    else:
        solver.psi_convention = convention

    def sample(request):
        np.testing.assert_array_equal(request, grid if convention == 0 else 1.0 - grid)
        assert not np.shares_memory(request, profiles.psi_n)
        x = request if convention == 0 else 1.0 - request
        return request, 2 + x, x - 0.5, profiles.axis_pressure_Pa * (1 - x), -3 + x

    solver.get_profiles.side_effect = sample
    diagnostics = source_profile_diagnostics(solver, profiles)
    solver.get_profiles.call_args.args[0].fill(-1)
    np.testing.assert_array_equal(profiles.psi_n, grid)
    profiles.psi_n.fill(-2)
    np.testing.assert_array_equal(diagnostics["psi_n"], grid)
    np.testing.assert_allclose(diagnostics["realized_pressure_Pa"], profiles.axis_pressure_Pa * (1 - grid))
    np.testing.assert_allclose(diagnostics["realized_native_pprime"], -3 + grid)
    np.testing.assert_allclose(diagnostics["realized_native_ffprime"], (2 + grid) * (grid - 0.5))


def test_no_active_equilibrium_uses_direct_convention_and_contiguous_doubles(profiles, solver):
    solver._tMaker_equil = None
    solver.psi_convention = 1
    grid = np.repeat(profiles.psi_n.astype(np.float32), 2)[::2]
    profiles = TokaMakerProfiles(grid, profiles.pprime, profiles.ffprime, profiles.axis_pressure_Pa)
    expected = 1.0 - grid.astype(np.float64)
    solver.get_profiles.return_value[0] = expected
    diagnostics = source_profile_diagnostics(solver, profiles)
    (request,) = solver.get_profiles.call_args.args
    assert request.dtype == np.float64 and request.flags.c_contiguous
    np.testing.assert_array_equal(request, expected)
    np.testing.assert_array_equal(diagnostics["psi_n"], grid)


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize(
    "invalid", [None, False, True, np.bool_(True), -1, 2, 1.0, "1", np.array([1]), np.timedelta64(1, "s")]
)
def test_reject_invalid_convention_before_sampling(profiles, solver, active, invalid):
    if active:
        solver.psi_convention = 0
        solver._tMaker_equil = SimpleNamespace(psi_convention=invalid)
    else:
        solver.psi_convention = invalid
    with pytest.raises(ValueError, match="psi_convention"):
        source_profile_diagnostics(solver, profiles)
    solver.get_profiles.assert_not_called()


def test_missing_active_convention_does_not_fall_back_to_parent(profiles, solver):
    solver.psi_convention = 0
    solver._tMaker_equil = Mock()
    with pytest.raises(ValueError, match="psi_convention"):
        source_profile_diagnostics(solver, profiles)
    solver.get_profiles.assert_not_called()


@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("alias", [False, True])
def test_reject_changed_grid_even_if_solver_mutates_and_echoes_request(profiles, solver, alias, convention):
    solver.psi_convention = convention
    original = profiles.psi_n.copy()
    values = solver.get_profiles.return_value

    def changed_grid(request):
        grid = request if alias else request.copy()
        grid[1] = np.nextafter(grid[1], 1.0)
        return grid, *values[1:]

    solver.get_profiles.side_effect = changed_grid
    with pytest.raises(ValueError, match="psi_n.*exactly"):
        source_profile_diagnostics(solver, profiles)
    np.testing.assert_array_equal(profiles.psi_n, original)


@pytest.mark.parametrize("result", [None, (0,) * 4, (0,) * 6])
def test_require_five_return_values(profiles, solver, result):
    solver.get_profiles.return_value = result
    with pytest.raises(ValueError, match="get_profiles.*5 vectors"):
        source_profile_diagnostics(solver, profiles)


@pytest.mark.parametrize(
    "index,name", list(enumerate(("psi_n", "F", "Fprime", "pressure", "pprime")))
)
@pytest.mark.parametrize(
    "bad,reason",
    [
        (1.0, "shape"),
        (np.ones(1), "shape"),
        (np.ones((4, 1)), "shape"),
        (np.ones(5), "shape"),
        (np.ones(4, dtype=complex), "real numeric"),
        (np.ones(4, dtype=bool), "real numeric"),
        (["1"] * 4, "real numeric"),
        (np.ma.array([0.0, 0.125, 0.7, 1.0], mask=[True, False, False, False]), "masked"),
        ([1.0, 2.0, 3.0, np.nan], "finite"),
        ([1.0, 2.0, np.inf, 0.0], "finite"),
        ([-np.inf, 2.0, 3.0, 0.0], "finite"),
    ],
)
def test_reject_invalid_vector_before_arithmetic(profiles, solver, index, name, bad, reason):
    solver.get_profiles.return_value[index] = bad
    with pytest.raises(ValueError, match=rf"get_profiles {name} .*{reason}"):
        source_profile_diagnostics(solver, profiles)


def test_accept_unmasked_vectors(profiles, solver):
    values = solver.get_profiles.return_value
    values[:] = [np.ma.array(v, mask=False) for v in values]
    diagnostics = source_profile_diagnostics(solver, profiles)
    np.testing.assert_array_equal(diagnostics["realized_native_pprime"], [8.0, 6.0, 2.0, 0.0])


def test_reject_overflow_from_finite_f_and_fprime(profiles, solver):
    solver.get_profiles.return_value[1][1] = np.finfo(float).max
    with np.errstate(over="raise"), pytest.raises(ValueError, match=r"F\*Fprime.*finite"):
        source_profile_diagnostics(solver, profiles)


def test_reject_product_underflow_to_zero(profiles, solver):
    values = solver.get_profiles.return_value
    values[1][1], values[2][1] = 1e-200, 1e-180
    with np.errstate(all="raise"), pytest.raises(ValueError, match=r"F\*Fprime.*underflow"):
        source_profile_diagnostics(solver, profiles)


def test_preserve_signed_zeros_and_subnormal_product(profiles, solver):
    solver.get_profiles.return_value[1:3] = [
        np.array([-0.0, 1e-150, 2.0, -2.0]),
        np.array([1.0, 1e-167, 0.0, -0.0]),
    ]
    with np.errstate(all="raise"):
        product = source_profile_diagnostics(solver, profiles)["realized_native_ffprime"]
    np.testing.assert_array_equal(product, [-0.0, 1e-317, 0.0, 0.0])
    np.testing.assert_array_equal(np.signbit(product), [True, False, False, False])


def test_integer_vectors_multiply_without_wraparound(profiles, solver):
    solver.get_profiles.return_value[1:3] = [np.full(4, 100, dtype=np.int8)] * 2
    diagnostics = source_profile_diagnostics(solver, profiles)
    np.testing.assert_array_equal(diagnostics["realized_native_ffprime"], [10000] * 4)


def test_preserve_backend_exception(profiles, solver):
    error = ValueError("backend failed while sampling")
    solver.get_profiles.side_effect = error
    with pytest.raises(ValueError) as caught:
        source_profile_diagnostics(solver, profiles)
    assert caught.value is error
