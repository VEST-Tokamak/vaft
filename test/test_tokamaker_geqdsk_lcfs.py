"""Synthetic VAFT 16.9E gEQDSK file roundtrip of modeled LCFS endpoint arithmetic.

In OpenFUSIONToolkit (OFT) v26.9, gs_save_eqdsk in src/physics/grad_shaf_util.F90
samples both derivatives at psi_surf even when the contour uses a padded
psi_trace (lines 1081–1083). The COCOS=2 transform negates flux and both
derivatives (lines 1254–1264). We model fixed-amplitude linear tables and the
negative normalized flux branch of linterp_fp in src/physics/grad_shaf_profiles.F90,
which returns zero.

VAFT writes the synthetic samples in 16.9E format. This test does not exercise
OFT's single-precision REAL(...,4) serialization (gs_save_eqdsk, lines 1281–1282),
reproduce a native solver run, or verify Grad–Shafranov equilibrium. The rounded
file alone cannot establish why an endpoint is zero.

For both fixtures, the analytic pressures are whole pascals from 0 to 240 Pa.
They roundtrip exactly in 16.9E, so only floating-point arithmetic contributes
to the pressure residual's 1e-12 Pa error budget.
"""

import numpy as np
import pytest

from vaft.code.tokamaker import TokaMakerProfiles, collect_tokamaker_outputs
from vaft.data.eqdsk import write_geqdsk


@pytest.mark.parametrize("axis, edge, overrun", [
    pytest.param(0.008, 0.0, False, id="exact"),
    pytest.param(0.015, 0.007, True, id="one-ulp-outside"),
])
@pytest.mark.parametrize("pp_edge", [2e4, 0.0], ids=["nonzero-pprime", "zero-pprime"])
@pytest.mark.parametrize("ff_edge", [0.04, 0.0], ids=["nonzero-ffprime", "zero-ffprime"])
def test_synthetic_vaft_16_9e_file_roundtrip_of_modeled_lcfs_endpoint_arithmetic(
    tmp_path, axis, edge, overrun, pp_edge, ff_edge
):
    # Same flux span in two gauges [Wb/rad]. VAFT psi_N goes axis -> LCFS,
    # while native psihat goes 1 -> 0. Keep the exporter's subtraction order.
    n = 5
    psi_n = np.arange(n) / (n - 1)
    span = axis - edge
    assert span == 0.008
    psi_surf = axis - span * psi_n
    psihat = (psi_surf - edge) / span
    assert np.all((0 < psihat[:-1]) & (psihat[:-1] <= 1))
    if overrun:
        assert psi_surf[-1] == np.nextafter(edge, -np.inf)
        assert -np.finfo(float).eps < psihat[-1] < 0
    else:
        assert psihat[-1] == 0

    # Native dp/dpsi [Pa/(Wb/rad)] and d(F^2/2)/dpsi [(T m)^2/(Wb/rad)].
    # Each genuine edge zero has a nonzero penultimate sample.
    profiles = TokaMakerProfiles(
        psi_n=np.array([0., 1.]), pprime=np.array([4e4, pp_edge]),
        ffprime=np.array([0.08, ff_edge]), axis_pressure_Pa=span * (4e4 + pp_edge) / 2,
    )
    tables = profiles.solver_tables()

    def sample(table):
        assert table["type"] == "linterp"
        # Reverse the public knots as in TokaMaker create_prof_file. COCOS 2
        # negates native psi and hence both derivatives. No outside fit.
        return -np.interp(psihat, 1 - table["x"][::-1], table["y"][::-1], left=0.)

    # Analytic integrals of the intended linear sources on the closed grid.
    # The circular R,Z grid only supplies geometry for the VAFT reader.
    u = 1 - psi_n
    pp = pp_edge + (4e4 - pp_edge) * u
    ff = ff_edge + (0.08 - ff_edge) * u
    offset = np.linspace(-0.2, 0.2, n)
    radius_sq = offset[:, None]**2 + offset[None, :]**2
    write_geqdsk({
        "CASE": "synthetic COCOS=2", "NW": n, "NH": n,
        "RLEFT": 0.2, "RDIM": 0.4, "ZDIM": 0.4, "RMAXIS": 0.4,
        "RCENTR": 0.4, "BCENTR": 0.2, "CURRENT": 1e5, "QPSI": np.ones(n),
        "SIMAG": -axis, "SIBRY": -edge, "PSIRZ": -axis + span * radius_sq / 0.2**2,
        "PRES": span * u * (pp + pp_edge) / 2,
        "FPOL": np.sqrt(0.08**2 + span * u * (ff + ff_edge)),
        "PPRIME": sample(tables["pp_prof"]), "FFPRIM": sample(tables["ffp_prof"]),
    }, tmp_path / "g000001.00000")

    result = collect_tokamaker_outputs(tmp_path)
    assert "_geqdsk_error" not in result.scalars, result.scalars
    g = result.geqdsk[0]
    ods = result.ods["equilibrium.time_slice.0.profiles_1d"]
    # OMAS stores full flux [Wb] and derivatives per Wb. The g-file keeps
    # the true boundary in its header even when the sample fell outside.
    assert (g["SIMAG"], g["SIBRY"]) == (-axis, -edge)
    step = (g["SIBRY"] - g["SIMAG"]) / (n - 1)
    np.testing.assert_allclose(ods["psi"], 2 * np.pi * (-axis + span * psi_n), atol=1e-16, rtol=0)
    for key, field, source, primitive in (
        ("PPRIME", "dpressure_dpsi", pp, g["PRES"]),
        ("FFPRIM", "f_df_dpsi", ff, g["FPOL"]**2 / 2),
    ):
        raw = g[key]
        np.testing.assert_allclose(raw[:-1], -source[:-1], atol=0, rtol=1e-15)
        assert raw[-1] == (0.0 if overrun else -source[-1])
        np.testing.assert_allclose(ods[field], raw / (2 * np.pi), atol=0, rtol=1e-15)

        # Trapezoids are exact here. Only a lost nonzero endpoint leaves a
        # missing half-cell contribution. Here PRES is integral in Pa and
        # VAFT's 16.9E rounds F < 0.1 T m by at most 5e-12 T m, so the
        # error in the difference of F^2/2 is below 1e-12 T^2 m^2.
        drop = primitive[-2] - primitive[-1]
        missing = drop + step * (raw[-2] + raw[-1]) / 2
        expected = step * source[-1] / 2 if overrun else 0.0
        assert missing == pytest.approx(expected, abs=1e-12, rel=0), key
