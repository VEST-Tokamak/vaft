import matplotlib
import numpy as np
import pytest
from scipy.io import savemat

from vaft.data.vfit import read_vfit

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _grid():
    return {"ContourR": np.array([0.1, 0.2, 0.3]), "ContourZ": np.array([-0.1, 0.1])}


def _surfaces(count: int):
    r = np.array([[0.15, 0.16, 0.15, 0.14], [0.1, 0.3, 0.3, 0.1]], dtype=float)
    z = np.array([[0.0, 0.01, 0.0, -0.01], [-0.1, -0.1, 0.1, 0.1]], dtype=float)
    if count == 1:
        return {"R": r, "Z": z}
    return {"R": np.stack((r, r + 0.01), axis=-1), "Z": np.stack((z, z), axis=-1)}


def _common(count: int):
    wall = np.array([[0.8, -0.1, 0.02, 0.03], [0.8, 0.1, 0.02, 0.03]])
    current = np.array([[1.0, 2.0], [3.0, 4.0]])[:, :count]
    return {
        "Grid": _grid(),
        "VESTGeometry": {"Wall": wall},
        "Eddy": {"WallCurrent": current},
        "Magnetics": {
            "R": np.array([0.15, 0.25]),
            "Z": np.array([-0.05, 0.05]),
            "Residual": np.array([0.1, -0.2]),
        },
        "shotNumber": 12345,
    }


def _gse_payload(count: int = 2):
    psi = np.array([[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])
    if count > 1:
        psi = np.stack((psi, psi + 1.0), axis=-1)
    payload = _common(count)
    payload.update(
        {
            "ProfileTime": np.arange(1, count + 1) * 100,
            "ConstBtor": 0.17,
            "ProfFitContour": {"Psi": psi},
            "ProfFitShape": {
                "Rmag": np.linspace(0.15, 0.16, count),
                "Zmag": np.zeros(count),
                "PsiA": np.zeros(count),
                "PsiB": np.ones(count),
            },
            "ProfFitConstMHD": {
                "Ip": np.linspace(10_000.0, 20_000.0, count),
                "BetaP": np.linspace(0.1, 0.2, count),
                "BetaT": np.linspace(0.01, 0.02, count),
                "BetaN": np.linspace(1.0, 2.0, count),
                "Lint": np.linspace(0.3, 0.4, count),
                "Wmag": np.linspace(100.0, 200.0, count),
                "q0": np.linspace(1.0, 1.1, count),
            },
            "ProfFitFluxSurf": _surfaces(count),
            "ProfFitProfile": {
                "PsiN": np.tile(np.array([0.0, 1.0]), (count, 1)),
                "F": np.tile(np.array([0.2, 0.1]), (count, 1)),
                "P": np.tile(np.array([1000.0, 0.0]), (count, 1)),
                "q": np.tile(np.array([1.0, 2.0]), (count, 1)),
                "J": np.tile(np.array([3.0, 0.0]), (count, 1)),
            },
        }
    )
    return payload


def _fem_payload(count: int = 1):
    psi = np.array([[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])
    if count > 1:
        psi = np.stack((psi, psi + 1.0), axis=-1)
    payload = _common(count)
    payload.update(
        {
            "FitTime": np.arange(1, count + 1) * 300,
            "Contour": {"Psi": psi},
            "ConstShape": {
                "Rmag": np.linspace(0.15, 0.16, count),
                "Zmag": np.zeros(count),
                "PsiA": np.zeros(count),
                "PsiB": np.ones(count),
            },
            "ConstMHD": {
                "Ip": np.linspace(10_000.0, 20_000.0, count),
                # The FEM post-processing pairs Lint with the closed-surface
                # current; equal to Ip here so the ratio is 1 unless a test sets it.
                "IpReconstructedClosed": np.linspace(10_000.0, 20_000.0, count),
                "Lint": np.ones(count) * 0.3,
            },
            "FluxSurface": _surfaces(count),
            "Profile": {
                "PsiN": np.tile(np.array([0.0, 1.0]), (count, 1)),
                "q": np.tile(np.array([1.0, 2.0]), (count, 1)),
                "J": np.tile(np.array([3.0, 0.0]), (count, 1)),
            },
        }
    )
    return payload


def _write(path, payload):
    savemat(path, payload)
    return path


def test_gse_multislice_maps_profiles_flux_and_passive_wall(tmp_path):
    result = read_vfit(_write(tmp_path / "Equilibrium.mat", _gse_payload()))

    assert result.kind == "gse"
    assert result.shot == 12345
    assert np.allclose(result.times, [0.1, 0.2])

    ods = result.to_omas()
    assert np.allclose(ods["equilibrium.time"], [0.1, 0.2])
    assert ods["equilibrium.time_slice.0.profiles_2d.0.psi"].shape == (3, 2)
    assert np.allclose(
        ods["equilibrium.time_slice.0.profiles_2d.0.psi"],
        np.array([[0.0, 0.3], [0.1, 0.4], [0.2, 0.5]]) * (2.0 * np.pi),
    )
    assert np.allclose(
        ods["equilibrium.time_slice.0.profiles_1d.pressure"], [1000.0, 0.0]
    )
    assert "equilibrium.time_slice.0.profiles_1d.f_df_dpsi" in ods
    assert ods["equilibrium.time_slice.1.global_quantities.beta_pol"] == pytest.approx(
        0.2
    )
    assert ods["equilibrium.vacuum_toroidal_field.r0"] == pytest.approx(0.4)
    assert np.allclose(ods["equilibrium.vacuum_toroidal_field.b0"], [0.17, 0.17])
    assert len(ods["pf_passive.loop"]) == 2
    assert np.allclose(ods["pf_passive.loop.1.current"], [3.0, 4.0])


def test_gse_energy_mhd_is_the_kinetic_energy_not_the_magnetic_one(tmp_path):
    # VFIT's post-processing writes Wkin = 3/2 * <p>_V * V (IMAS energy_mhd,
    # 3/2 int p dV) and Wmag = int Bp^2 dV / (2 mu0) (only used for Lint).
    # Give them clearly different values so a swapped mapping cannot pass.
    volume = np.array([0.8, 0.9])
    mean_pressure = np.array([400.0, 600.0])
    w_kin = 1.5 * mean_pressure * volume
    w_mag = np.array([3_000.0, 4_000.0])
    payload = _gse_payload()
    payload["ProfFitShape"]["Volume"] = volume
    payload["ProfFitConstMHD"]["Wkin"] = w_kin
    payload["ProfFitConstMHD"]["Wmag"] = w_mag

    ods = read_vfit(_write(tmp_path / "Equilibrium.mat", payload)).to_omas()

    for index in range(2):
        energy = ods[f"equilibrium.time_slice.{index}.global_quantities.energy_mhd"]
        assert energy == pytest.approx(w_kin[index])
        assert energy == pytest.approx(1.5 * mean_pressure[index] * volume[index])
        assert energy != pytest.approx(w_mag[index])


def test_gse_without_wkin_leaves_energy_mhd_unset(tmp_path):
    payload = _gse_payload(count=1)
    payload["ProfFitConstMHD"]["Wmag"] = 3_000.0

    ods = read_vfit(_write(tmp_path / "Equilibrium.mat", payload)).to_omas()

    assert "equilibrium.time_slice.0.global_quantities.energy_mhd" not in ods


def test_gse_li_3_is_built_from_wmag_not_copied_from_lint(tmp_path):
    # The GSE Lint is li(1) (normalised by the boundary-averaged Bp), so it
    # must not land in li_3. IMAS li_3 = 2 int Bp^2 dV / (mu0^2 Ip^2 R0) with
    # int Bp^2 dV = 2 mu0 Wmag and VFIT's R0 = 0.4 m.
    mu0 = 4e-7 * np.pi
    payload = _gse_payload()
    ip = payload["ProfFitConstMHD"]["Ip"]
    w_mag = np.array([30.0, 90.0])
    payload["ProfFitConstMHD"]["Wmag"] = w_mag
    expected = 4.0 * w_mag / (mu0 * ip**2 * 0.4)

    ods = read_vfit(_write(tmp_path / "Equilibrium.mat", payload)).to_omas()

    for index in range(2):
        li_3 = ods[f"equilibrium.time_slice.{index}.global_quantities.li_3"]
        assert li_3 == pytest.approx(expected[index])
        assert li_3 != pytest.approx(payload["ProfFitConstMHD"]["Lint"][index])


def test_gse_without_wmag_leaves_li_3_unset(tmp_path):
    payload = _gse_payload(count=1)
    del payload["ProfFitConstMHD"]["Wmag"]  # Lint (li(1)) stays

    ods = read_vfit(_write(tmp_path / "Equilibrium.mat", payload)).to_omas()

    assert "equilibrium.time_slice.0.global_quantities.li_3" not in ods


def test_fem_li_3_is_renormalised_from_the_magnetic_axis_to_r0(tmp_path):
    # The FEM Lint is already the li_3 form, but divided by Rmag instead of
    # VFIT's 0.4 m reference radius.
    payload = _fem_payload()
    payload["ConstMHD"]["Lint"] = np.array([0.5])
    payload["ConstShape"]["Rmag"] = np.array([0.48])

    ods = read_vfit(_write(tmp_path / "ElementAnalysis.mat", payload)).to_omas()

    assert ods["equilibrium.time_slice.0.global_quantities.li_3"] == pytest.approx(
        0.5 * 0.48 / 0.4
    )


def test_fem_li_3_is_renormalised_from_the_closed_surface_current_to_ip(tmp_path):
    """The FEM Lint is 4 W / (mu0 Ic^2 Rmag) with Ic = IpReconstructedClosed;
    IMAS li_3 uses the slice's own ip, so the stored value carries (Ic/ip)^2
    (cold review 0.8.0 delta-absorb-18 F1). Donor 44780 at 302 ms: ip 263.1 kA,
    Ic 237.0 kA, Lint 1.5 at Rmag 0.4 would be read back 1.232x too large."""
    from vaft.formula.equilibrium import internal_inductance_from_li_3_R0

    payload = _fem_payload()
    payload["ConstMHD"]["Ip"] = np.array([2.0e5])
    payload["ConstMHD"]["IpReconstructedClosed"] = np.array([1.0e5])
    payload["ConstMHD"]["Lint"] = np.array([0.5])
    payload["ConstShape"]["Rmag"] = np.array([0.48])

    ods = read_vfit(_write(tmp_path / "ElementAnalysis.mat", payload)).to_omas()

    li_3 = ods["equilibrium.time_slice.0.global_quantities.li_3"]
    assert li_3 == pytest.approx(0.5 * 0.48 / 0.4 * 0.5**2)  # 0.15
    # Inverting with the slice ip, as formula_wrapper does, recovers the donor's own W_mag.
    mu0 = 4e-7 * np.pi
    w_donor = 0.5 * mu0 * 1.0e5**2 * 0.48 / 4.0
    w_back = internal_inductance_from_li_3_R0(li_3, 0.4) * 2.0e5**2 / 2.0
    assert w_back == pytest.approx(w_donor)
    assert "li_3" not in ods["equilibrium.ids_properties.comment"]


def test_fem_li_3_at_the_donor_302ms_slice_is_divided_by_1_232(tmp_path):
    # The verifier's probe numbers: ip 263.1 kA, Ic 237.0 kA, stored 0.3589 before the fix.
    payload = _fem_payload()
    payload["ConstMHD"]["Ip"] = np.array([263.1e3])
    payload["ConstMHD"]["IpReconstructedClosed"] = np.array([237.0e3])
    payload["ConstShape"]["Rmag"] = np.array([0.4])
    payload["ConstMHD"]["Lint"] = np.array([0.3589])

    ods = read_vfit(_write(tmp_path / "ElementAnalysis.mat", payload)).to_omas()

    assert ods["equilibrium.time_slice.0.global_quantities.li_3"] == pytest.approx(
        0.3589 / 1.232, rel=2e-3
    )


@pytest.mark.parametrize("closed", [0.0, None])
def test_fem_li_3_is_unset_with_a_note_when_the_closed_current_is_zero_or_absent(tmp_path, closed):
    # Donor 44780 at 296 ms: IpReconstructedClosed 0.0 kA, Lint 2.1e9. Not invertible.
    payload = _fem_payload()
    if closed is None:
        del payload["ConstMHD"]["IpReconstructedClosed"]
    else:
        payload["ConstMHD"]["IpReconstructedClosed"] = np.array([closed])
    payload["ConstMHD"]["Lint"] = np.array([2.1e9])

    ods = read_vfit(_write(tmp_path / "ElementAnalysis.mat", payload)).to_omas()

    assert "equilibrium.time_slice.0.global_quantities.li_3" not in ods
    assert "li_3 left unset at t=0.3000 s" in ods["equilibrium.ids_properties.comment"]


def test_fem_li_3_outside_the_sanity_window_is_unset_with_a_note(tmp_path):
    payload = _fem_payload()
    payload["ConstMHD"]["IpReconstructedClosed"] = np.array([1.0e4])
    payload["ConstMHD"]["Lint"] = np.array([2.1e9])  # 2.1e9 * 0.15 / 0.4 * 1 = 7.9e8

    ods = read_vfit(_write(tmp_path / "ElementAnalysis.mat", payload)).to_omas()

    assert "equilibrium.time_slice.0.global_quantities.li_3" not in ods
    assert "outside (0, 10)" in ods["equilibrium.ids_properties.comment"]


def test_fem_omits_unavailable_pressure_and_appends(tmp_path):
    gse = read_vfit(_write(tmp_path / "Equilibrium.mat", _gse_payload(count=1)))
    fem = read_vfit(_write(tmp_path / "ElementAnalysis.mat", _fem_payload()))

    ods = gse.to_omas(include_pf_passive=False)
    fem.to_omas(ods, include_pf_passive=False)

    assert fem.kind == "fem"
    assert len(ods["equilibrium.time_slice"]) == 2
    assert ods["equilibrium.time_slice.1.time"] == pytest.approx(0.3)
    assert "equilibrium.time_slice.1.profiles_1d.pressure" not in ods
    assert np.allclose(ods["equilibrium.time_slice.1.profiles_1d.j_tor"], [3.0, 0.0])


def test_vfit_plot_helpers_cover_equilibrium_profiles_wall_and_residuals(tmp_path):
    result = read_vfit(_write(tmp_path / "Equilibrium.mat", _gse_payload(count=1)))
    equilibrium_ax = result.plot_equilibrium(show_flux_surfaces=False)
    profiles_figure, profile_axes = result.plot_profiles()
    wall_ax = result.plot_wall_currents()
    residual_ax = result.plot_magnetics_residuals()

    assert equilibrium_ax.get_title().startswith("VFIT GSE psi")
    assert len(profile_axes.reshape(-1)) == 4
    assert len(wall_ax.collections) == 1
    assert len(residual_ax.collections) == 1
    plt.close(equilibrium_ax.figure)
    plt.close(profiles_figure)
    plt.close(wall_ax.figure)
    plt.close(residual_ax.figure)

    fem = read_vfit(_write(tmp_path / "ElementAnalysis.mat", _fem_payload()))
    with pytest.raises(ValueError, match="Pressure"):
        fem.plot_equilibrium(quantity="pressure")


def test_gse_plot_profiles_defaults_to_first_time_and_honors_time_index(tmp_path):
    import vaft.data

    payload = _gse_payload(count=2)
    payload["ProfFitProfile"]["q"][1] = [4.0, 5.0]
    result = vaft.data.read_vfit(_write(tmp_path / "Equilibrium.mat", payload))

    for kwargs, expected_q in [({}, [1.0, 2.0]), ({"time_index": 1}, [4.0, 5.0])]:
        figure, axes = plt.subplots(2, 2)
        try:
            returned_figure, returned_axes = result.plot_profiles(axes=axes, **kwargs)
            assert returned_figure is figure
            np.testing.assert_array_equal(returned_axes, axes)

            q_ax, pressure_ax = axes[:, 0]
            (q_line,) = q_ax.lines
            (pressure_line,) = pressure_ax.lines
            np.testing.assert_allclose(q_line.get_xdata(), [0.0, 1.0])
            np.testing.assert_allclose(q_line.get_ydata(), expected_q)
            np.testing.assert_allclose(pressure_line.get_ydata(), [1000.0, 0.0])
            assert pressure_ax.get_ylabel() == "Pressure [Pa]"
        finally:
            plt.close(figure)


def test_rejects_unknown_or_mismatched_result_kind(tmp_path):
    invalid = _write(tmp_path / "unknown.mat", {"not_vfit": 1})
    with pytest.raises(ValueError, match="Unsupported VFIT MAT result"):
        read_vfit(invalid)

    gse = _write(tmp_path / "Equilibrium.mat", _gse_payload(count=1))
    with pytest.raises(ValueError, match="Requested kind"):
        read_vfit(gse, kind="fem")


def test_v73_error_is_actionable(tmp_path):
    import h5py

    source = tmp_path / "v73.mat"
    with h5py.File(source, "w") as handle:
        handle["not_a_v5_mat"] = [1]
    with pytest.raises(ValueError, match="v7.3/HDF5"):
        read_vfit(source)


def test_to_imas_forwards_local_target_as_hdf5_uri(tmp_path, monkeypatch):
    import vaft.imas.omas_imas

    result = read_vfit(_write(tmp_path / "Equilibrium.mat", _gse_payload(count=1)))
    called = {}

    def fake_save(ods, **kwargs):
        called["ods"] = ods
        called.update(kwargs)
        return ["equilibrium"]

    monkeypatch.setattr(vaft.imas.omas_imas, "save_omas_imas", fake_save)
    assert result.to_imas(tmp_path / "imas-output", new=True) == ["equilibrium"]
    assert called["new"] is True
    assert called["uri"].startswith("imas:hdf5?path=")
    assert "equilibrium" in called["ods"]


def test_to_imas_hdf5_roundtrip_when_imas_is_installed(tmp_path):
    pytest.importorskip("imas")
    from vaft.imas.omas_imas import load_omas_imas

    result = read_vfit(_write(tmp_path / "Equilibrium.mat", _gse_payload(count=1)))
    target = tmp_path / "imas-output"
    # OMAS bundled with the test runtime supplies the 3.40 schema; the VFIT
    # writer itself accepts any caller-selected IMAS DD version.
    result.to_imas(target, new=True, imas_version="3.40.0")
    loaded = load_omas_imas(
        uri="imas:hdf5?path=" + str(target),
        paths=[["equilibrium"]],
        verbose=False,
        imas_version="3.40.0",
    )
    assert np.allclose(loaded["equilibrium.time"], [0.1])
    assert loaded["equilibrium.time_slice.0.profiles_2d.0.psi"].shape == (3, 2)
