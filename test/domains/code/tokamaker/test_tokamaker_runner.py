"""Unit tests for the in-process TokaMaker runner using a fake OpenFUSIONToolkit.

The fake harness lives in ``test/tokamaker_fakes.py`` (shared with the
evolution/stability tests). These tests pin the adapter's lifecycle contract:
call order, ``reset()`` in all paths, the ``OFT_env`` singleton handling,
error mapping, and the g-file/sidecar outputs.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tokamaker_fakes import make_fake_oft, make_inputs

from vaft.code.tokamaker import TokaMakerConfig, run_tokamaker
from vaft.code.tokamaker._oft import get_oft_env, import_oft


def test_run_lifecycle_order_and_outputs(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    config = TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path, maxits=60)

    result = run_tokamaker(make_inputs(tmp_path), config)

    names = [entry[0] for entry in calls]
    assert names == [
        "init", "setup_mesh", "setup_regions", "setup", "set_coil_currents",
        "set_targets", "set_profiles", "init_psi", "solve", "save_eqdsk", "reset",
    ]
    setup = calls[names.index("setup")]
    assert setup[1:] == (config.order, pytest.approx(0.06))
    assert calls[names.index("set_targets")][1] == {"Ip": pytest.approx(51.0e3)}

    save_name, save_kwargs = calls[names.index("save_eqdsk")][1:]
    assert Path(save_name).name == "g039915.00325"
    assert save_kwargs["cocos"] == config.eqdsk_cocos
    assert save_kwargs["run_info"] == "# 39915 325ms"
    # RBBBS/ZBBBS must be the LCFS itself, not the 1 - lcfs_pad surface
    assert save_kwargs["truncate_eq"] is False
    assert save_kwargs["lcfs_pad"] == config.eqdsk_lcfs_pad

    assert result.ok
    assert result.returncode == 0
    assert result.gfile is not None and result.gfile.name == "g039915.00325"
    assert result.scalars["converged"] is True
    assert result.scalars["q_95"] == pytest.approx(5.0)
    assert result.scalars["coil_currents_A"]["PF1"] == pytest.approx(-640.0)
    assert result.scalars["diverted"] is False
    assert result.scalars["lim_point"] == pytest.approx([0.105, 0.0])
    # the fake g-file is not parseable; that stays best-effort
    assert "_geqdsk_error" in result.scalars


def _fake_seed_binding(monkeypatch, version, nargs, has_vcoil):
    calls, _ = make_fake_oft(monkeypatch)
    if version is not None:
        monkeypatch.setattr(sys.modules["OpenFUSIONToolkit"], "__version__", version, raising=False)
    interface = types.ModuleType("OpenFUSIONToolkit.TokaMaker._interface")
    if nargs is not None:
        interface.tokamaker_set_psi_dt = types.SimpleNamespace(argtypes=[object] * nargs)
    interface.oftpy_lib = types.SimpleNamespace()
    if has_vcoil:
        interface.oftpy_lib.tokamaker_set_vcoil = object()
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    return calls


@pytest.mark.parametrize("version,nargs,scales_in_oft", [
    (None, 4, False),  # 43a328db
    ("1.0.0-beta7.dev1", 4, False),
    ("1.0.0-beta7.dev1", 6, True),
    ("@CMAKE_PROJECT_VERSION@", 6, True),
    ("26.6", 6, True),
    ("26.9", 6, True),
])
def test_equilibrium_seed_integrates_to_mu0_ip(tmp_path, monkeypatch, version, nargs, scales_in_oft):
    from vaft.process.equilibrium import solovev_example

    calls = _fake_seed_binding(monkeypatch, version, nargs, scales_in_oft)
    eq = solovev_example(resolution=33, plasma_current=74000.)
    # Use the grid on which the analytic example normalizes its total current.
    points = np.array([(r, z) for r in eq.r for z in eq.z])
    area = (eq.r[1] - eq.r[0]) * (eq.z[1] - eq.z[0])
    mu0 = 4e-7 * np.pi

    def setup_mesh(self, *args):
        self.r = points
        self.np = len(points)

    def vac_solve(self, *, rhs_source):
        load = rhs_source * mu0 if scales_in_oft else rhs_source
        calls.append(("load", load.sum() * area))
        return np.zeros(self.np)

    solver = import_oft().TokaMaker
    monkeypatch.setattr(solver, "setup_mesh", setup_mesh)
    monkeypatch.setattr(solver, "vac_solve", vac_solve)
    config = TokaMakerConfig(workdir=tmp_path, init_equilibrium=eq)
    result = run_tokamaker(make_inputs(tmp_path), config)
    assert result.ok, result.error
    assert [call[1] for call in calls if call[0] == "load"] == pytest.approx([mu0 * 74000.])


@pytest.mark.parametrize("version,nargs,has_vcoil", [
    (None, 4, True), (None, 6, False), (None, 5, True), ("26.9", 4, False), (None, None, False),
])
def test_ambiguous_seed_units_stop_before_solve(tmp_path, monkeypatch, version, nargs, has_vcoil):
    calls = _fake_seed_binding(monkeypatch, version, nargs, has_vcoil)
    config = TokaMakerConfig(workdir=tmp_path, init_equilibrium=object())
    result = run_tokamaker(make_inputs(tmp_path), config)
    assert not result.ok
    assert "vac_solve(rhs_source) units" in result.error
    assert not any(call[0] in ("vac_solve", "solve") for call in calls)
    assert calls[-1][0] == "reset"


def test_vsc_coil_wires_the_stability_pair(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    config = TokaMakerConfig(
        shot=39915, time=0.325, workdir=tmp_path, vsc_coil="PF9", vsc_weight=0.5
    )

    result = run_tokamaker(make_inputs(tmp_path), config)

    names = [entry[0] for entry in calls]
    assert result.ok
    assert calls[names.index("set_coil_vsc")][1] == {"PF9_U": 1.0, "PF9_L": -1.0}
    reg_call = calls[names.index("coil_reg_term")]
    assert reg_call[1] == {"#VSC": 1.0}
    assert reg_call[3] == pytest.approx(0.5)
    # VSC is wired before the coil currents/targets, mirroring the OFT examples
    assert names.index("set_coil_vsc") < names.index("set_coil_currents")
    assert "set_coil_reg" in names


def test_no_vsc_calls_without_vsc_coil(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path))
    names = [entry[0] for entry in calls]
    assert "set_coil_vsc" not in names
    assert "set_coil_reg" not in names


def test_failed_solve_reports_error_and_still_resets(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch, solve_error="boom: no convergence")
    config = TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path)

    result = run_tokamaker(make_inputs(tmp_path), config)

    names = [entry[0] for entry in calls]
    assert "reset" in names and names[-1] == "reset"
    assert "save_eqdsk" not in names
    assert not result.ok
    assert result.returncode == 1
    assert "boom: no convergence" in result.error
    sidecar = json.loads((tmp_path / "tokamaker_result.json").read_text(encoding="utf-8"))
    assert sidecar["converged"] is False
    assert "boom" in sidecar["error"]


def test_two_consecutive_runs_share_the_singleton_env(tmp_path, monkeypatch):
    calls, fake_env_cls = make_fake_oft(monkeypatch)
    config = TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path)

    first = run_tokamaker(make_inputs(tmp_path), config)
    second = run_tokamaker(make_inputs(tmp_path), config)

    assert first.ok and second.ok
    inits = [entry for entry in calls if entry[0] == "init"]
    assert len(inits) == 2
    assert inits[0][1] is inits[1][1] is fake_env_cls.instance


def test_get_oft_env_reuses_existing_instance(monkeypatch):
    _, fake_env_cls = make_fake_oft(monkeypatch)
    env = get_oft_env(nthreads=2)
    assert env is fake_env_cls.instance
    assert get_oft_env(nthreads=8) is env  # second call reuses, never reconstructs


def test_import_oft_error_message_is_actionable(monkeypatch):
    # None entries make ``import OpenFUSIONToolkit`` fail even when the real
    # package is installed in this environment.
    monkeypatch.setitem(sys.modules, "OpenFUSIONToolkit", None)
    for name in list(sys.modules):
        if name.startswith("OpenFUSIONToolkit."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delenv("OFT_ROOTPATH", raising=False)

    with pytest.raises(ImportError) as excinfo:
        import_oft()

    message = str(excinfo.value)
    # The upstream wheel is the supported install; a source build goes through OFT_ROOTPATH.
    assert "pip install 'vaft[tokamaker]'" in message
    assert "openfusiontoolkit>=26.9" in message
    assert "OFT_ROOTPATH" in message
    # OFT_LIBRARY_DIR / OFT_INSTALL_DIR were read only by a local OFT fork, not upstream.
    assert "OFT_LIBRARY_DIR" not in message


def test_reused_workdir_never_yields_a_stale_gfile(tmp_path, monkeypatch):
    # first run at t=0.200 leaves g039915.00200 behind
    calls, _ = make_fake_oft(monkeypatch)
    config_a = TokaMakerConfig(shot=39915, time=0.200, workdir=tmp_path)
    first = run_tokamaker(make_inputs(tmp_path, time=0.200), config_a)
    assert first.gfile.name == "g039915.00200"

    # second run in the SAME workdir must carry ITS OWN g-file, not the older
    # (alphabetically first) one
    config_b = TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path)
    second = run_tokamaker(make_inputs(tmp_path, time=0.325), config_b)
    assert second.ok
    assert second.gfile.name == "g039915.00325"

    # and a FAILED run must not surface any earlier run's equilibrium
    make_fake_oft(monkeypatch, solve_error="boom")
    failed = run_tokamaker(make_inputs(tmp_path, time=0.400), config_b)
    assert not failed.ok
    assert failed.gfile is None
    assert failed.geqdsk == ()
    assert failed.ods is None


def test_limiter_search_excludes_the_vest_chambers_by_default(tmp_path, monkeypatch):
    # The chamber corners at |Z| = 1.185 m carry the most-interior wall flux but
    # are not connected to the core; with them as limiter candidates the
    # 39915 @ 325 ms "LCFS" floated 6 cm off the inboard limiter.
    make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker

    run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path))
    assert fake.settings_at_setup["lim_zmax"] == pytest.approx(0.6)

    run_tokamaker(
        make_inputs(tmp_path),
        TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path, lim_zmax=None),
    )
    assert fake.settings_at_setup["lim_zmax"] == pytest.approx(1.0e99)


VEST_LIMITER = [
    [0.105, 0.575], [0.1337, 0.7279], [0.1337, 1.185], [0.6, 1.185], [0.6, 0.6],
    [0.7, 0.6], [0.7, 0.585], [0.761, 0.585], [0.761, -0.585], [0.7, -0.585],
    [0.7, -0.6], [0.6, -0.6], [0.6, -1.185], [0.1337, -1.185], [0.1337, -0.7279],
    [0.105, -0.575], [0.105, 0.575],
]


def test_neck_faces_above_lim_zmax_stay_limiter_points():
    from vaft.code.tokamaker.runner import neck_limiter_points

    config = TokaMakerConfig()
    points = neck_limiter_points(VEST_LIMITER, config)

    z = np.abs(points[:, 1])
    one_cell = max(config.dx_plasma, config.dx_conductor)
    assert np.all((z > config.lim_zmax - one_cell) & (z <= config.neck_limiter_zmax))
    # the outboard step (0.7-0.761, |Z| = 0.585-0.6) sits within one cell of
    # lim_zmax and is covered explicitly, both halves
    step = points[(points[:, 0] >= 0.7) & (points[:, 0] <= 0.761)]
    assert np.any(np.isclose(step[:, 1], 0.585)) and np.any(np.isclose(step[:, 1], -0.585))
    # the inboard slant (0.105, 0.575) -> (0.1337, 0.7279), both halves
    slant = points[(points[:, 0] > 0.105) & (points[:, 0] < 0.1337)]
    assert slant[:, 1].max() > 0.7 and slant[:, 1].min() < -0.7
    # nothing from the chamber interior far above the neck
    assert z.max() <= 0.73
    assert len(neck_limiter_points(VEST_LIMITER, TokaMakerConfig(neck_limiter_zmax=None))) == 0


def test_the_cell_just_below_lim_zmax_is_covered_by_explicit_points():
    """OFT's lim_zmax cut is per cell (grad_shaf.F90: a cell with any node
    above it is skipped), so a wall face within one cell height below
    lim_zmax can lose every mesh limiter node it has. Pinned on a synthetic
    box: a step at lim_zmax - dx/2 gets explicit points, one at
    lim_zmax - 2 dx does not (cold review 0.8.0 delta-absorb-13-physics F2)."""
    from vaft.code.tokamaker.runner import neck_limiter_points

    config = TokaMakerConfig(lim_zmax=0.6, neck_limiter_zmax=0.73, dx_plasma=0.015,
                             dx_conductor=0.015)
    dx = config.dx_plasma
    z_in, z_out = config.lim_zmax - 0.5 * dx, config.lim_zmax - 2.0 * dx
    box = [
        [0.1, -1.0], [0.1, 1.0], [0.4, 1.0], [0.4, z_in], [0.5, z_in], [0.5, -1.0],
        [0.1, -1.0],
    ]
    points = neck_limiter_points(box, config)
    covered = points[np.isclose(points[:, 1], z_in)]
    assert covered[:, 0].min() == pytest.approx(0.4) and covered[:, 0].max() == pytest.approx(0.5)
    assert np.all(np.abs(points[:, 1]) > config.lim_zmax - dx)

    box_low = [[r, (z_out if z == z_in else z)] for r, z in box]
    far = neck_limiter_points(box_low, config)
    assert not np.any(np.isclose(far[:, 1], z_out))


def test_neck_points_reach_tokamaker_as_a_limiter_file(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker

    run_tokamaker(
        make_inputs(tmp_path, {"limiter": VEST_LIMITER}),
        TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path),
    )

    path = Path(fake.settings_at_setup["limiter_file"])
    lines = path.read_text().split("\n")
    assert path.parent == tmp_path
    assert int(lines[0]) == len([ln for ln in lines[1:] if ln.strip()]) > 0


def test_lcfs_leaving_the_wall_is_flagged(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker
    config = TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path)

    inside = run_tokamaker(make_inputs(tmp_path, {"limiter": VEST_LIMITER}), config)
    assert inside.scalars["lcfs_inside_wall"] is True

    # an LCFS pushed 2 cm through the center stack
    original = fake.trace_surf
    monkeypatch.setattr(fake, "trace_surf", lambda self, psi: original(self, psi) - [0.165, 0.0])
    crossed = run_tokamaker(make_inputs(tmp_path, {"limiter": VEST_LIMITER}), config)
    assert crossed.scalars["lcfs_inside_wall"] is False
    assert crossed.scalars["lcfs_wall_excursion_m"] == pytest.approx(0.02, abs=2e-3)


def test_failed_lcfs_trace_reports_the_wall_check_as_unknown(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker
    monkeypatch.setattr(fake, "trace_surf", lambda self, psi: None)

    result = run_tokamaker(
        make_inputs(tmp_path, {"limiter": VEST_LIMITER}),
        TokaMakerConfig(shot=39915, time=0.325, workdir=tmp_path),
    )

    assert "lcfs_inside_wall" in result.scalars
    assert result.scalars["lcfs_inside_wall"] is None


def test_long_workdir_falls_back_to_a_short_limiter_file(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker
    original_init = fake.__init__

    def init(self, env):
        original_init(self, env)

        def path2c(path):
            if len(path) > 200:   # OFT_PATH_SLEN
                raise ValueError("path too long")
            return path

        self._oft_env = types.SimpleNamespace(path2c=path2c)

    monkeypatch.setattr(fake, "__init__", init)
    deep = tmp_path / ("d" * 120) / ("e" * 120)
    deep.mkdir(parents=True)
    mesh = deep / "mesh.h5"
    mesh.write_bytes(b"")

    run_tokamaker(
        make_inputs(deep, {"limiter": VEST_LIMITER}, mesh_file=mesh),
        TokaMakerConfig(shot=39915, time=0.325, workdir=deep),
    )

    limiter_file = fake.settings_at_setup["limiter_file"]
    assert len(limiter_file) <= 200
    assert Path(limiter_file).read_text().split("\n")[0].isdigit()


def test_vessel_distribution_carries_the_summed_loop_currents(monkeypatch):
    # OFT spreads a coil's current as I * dist / area; at I = 1 A the region
    # must carry the sum of its loop currents, mixed signs included
    from vaft.code.tokamaker import runner

    # a 0.02 x 0.40 m strip, region id 7, cut into a grid of triangles
    rs, zs = np.linspace(0.80, 0.82, 3), np.linspace(-0.2, 0.2, 21)
    nodes = np.array([[r, z, 0.0] for z in zs for r in rs])
    cells = []
    for j in range(len(zs) - 1):
        for i in range(len(rs) - 1):
            a, b = j * len(rs) + i, j * len(rs) + i + 1
            c, d = a + len(rs), b + len(rs)
            cells += [[a, b, d], [a, d, c]]
    cells = np.array(cells)
    captured = {}
    mygs = types.SimpleNamespace(
        r=nodes, lc=cells, reg=np.full(len(cells), 7),
        set_coil_current_dist=lambda name, dist: captured.setdefault(name, dist),
    )
    meshing = types.SimpleNamespace(load_gs_mesh=lambda path: (None, None, None, {"W1": {"reg_id": 7}}, {}))
    monkeypatch.setattr(runner, "import_oft", lambda: types.SimpleNamespace(meshing=meshing))
    loops = [{"index": k, "r": 0.81, "z": z} for k, z in enumerate((-0.15, -0.05, 0.05, 0.15))]
    amps = {0: 300.0, 1: -100.0, 2: 250.0, 3: -50.0}
    inputs = types.SimpleNamespace(
        vessel_loop_currents={"W1": amps},
        geometry={"vessel": {"W1": {"loops": loops}}},
        mesh_file="mesh.h5",
    )

    totals = runner._apply_vessel_currents(mygs, inputs)

    assert totals == {"W1": pytest.approx(400.0)}
    dist = captured["W1"]
    tri = nodes[cells][:, :, :2]
    area = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                        - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    carried = float(np.sum(dist[cells].mean(axis=1) * area)) / float(area.sum())   # I = 1 A
    assert carried == pytest.approx(400.0, rel=0.05)
    # the distribution follows the loops: negative where the negative loops sit
    lower = nodes[:, 1] < -0.1
    assert dist[lower].mean() > 0 and dist[(nodes[:, 1] > -0.1) & (nodes[:, 1] < 0.0)].mean() < 0


def test_limiter_file_setting_matches_the_oft_settings_api(tmp_path):
    """OFT >= v26.6 converts ``limiter_file`` itself; older OFT takes the ``c_char_p``."""
    import ctypes

    from vaft.code.tokamaker.runner import _limiter_file_setting

    path = tmp_path / "limiter_points.dat"
    c_path = ctypes.c_char_p(str(path).encode())

    class SettingsObject:  # OFT >= v26.6: tokamaker_settings, converted in get_c_struct
        limiter_file = None

        def get_c_struct(self, oft_env):  # pragma: no cover - only its presence matters
            raise NotImplementedError

    class SettingsStruct(ctypes.Structure):  # OFT <= v1.0.0-beta7: the raw ctypes struct
        _fields_ = [("limiter_file", ctypes.c_char_p)]

    assert _limiter_file_setting(SettingsObject(), path, c_path) == str(path)
    assert _limiter_file_setting(SettingsStruct(), path, c_path) is c_path


def test_setup_model_helper_uses_the_new_api_and_falls_back():
    """OFT main after v26.9 (#350): one ``setup_model`` call; releases up to v26.9: the legacy sequence."""
    from vaft.code.tokamaker._oft import setup_model

    calls = []

    class NewApi:
        def setup_model(self, **kwargs):
            calls.append(("setup_model", kwargs))

    class OldApi:
        def setup_mesh(self, pts, lc, reg):
            calls.append(("setup_mesh",))

        def setup_regions(self, cond_dict=None, coil_dict=None):
            calls.append(("setup_regions", cond_dict, coil_dict))

        def setup(self, order=2, F0=0.0):
            calls.append(("setup", order, F0))

    setup_model(NewApi(), "pts", "lc", "reg", coil_dict={"PF1": {}}, order=3, F0=0.5)
    assert calls == [("setup_model", {"r": "pts", "lc": "lc", "reg": "reg", "cond_dict": None,
                                      "coil_dict": {"PF1": {}}, "order": 3, "F0": 0.5})]
    calls.clear()
    setup_model(OldApi(), "pts", "lc", "reg", coil_dict={"PF1": {}}, order=3, F0=0.5)
    assert calls == [("setup_mesh",), ("setup_regions", {}, {"PF1": {}}), ("setup", 3, 0.5)]
    calls.clear()
    setup_model(OldApi(), "pts", "lc", "reg", order=2, F0=1.0)  # fixed-boundary bridge: no regions
    assert calls == [("setup_mesh",), ("setup", 2, 1.0)]
