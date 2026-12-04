import numpy as np
import pytest

from vaft.process.camera_geometry import project_points, sweep_toroidal, toroidal_ring
from vaft.process.equilibrium import extract_flux_surface_contours
from vaft.omas.process_wrapper import _load_camera_intrinsics, _load_camera_pose


def _identity_camera():
    camera_matrix = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    dist_coeffs = np.zeros(5)
    rvec = np.zeros(3)
    tvec = np.zeros(3)
    return camera_matrix, dist_coeffs, rvec, tvec


def test_project_points_maps_point_on_axis_to_principal_point():
    camera_matrix, dist_coeffs, rvec, tvec = _identity_camera()
    # Camera looks down +Z (no rotation); a point straight ahead on the axis
    # projects to the principal point regardless of depth.
    world = np.array([[0.0, 0.0, 500.0]])
    uv, valid = project_points(world, rvec, tvec, camera_matrix, dist_coeffs)
    np.testing.assert_allclose(uv[0], [50.0, 50.0], atol=1e-9)
    assert valid[0]


def test_project_points_flags_points_behind_camera_invalid():
    camera_matrix, dist_coeffs, rvec, tvec = _identity_camera()
    world = np.array([[0.0, 0.0, 500.0], [0.0, 0.0, -500.0]])
    _, valid = project_points(world, rvec, tvec, camera_matrix, dist_coeffs)
    assert valid[0]
    assert not valid[1]


def test_project_points_flags_extreme_viewing_angle_invalid():
    # A point far off-axis (large normalized x/z) is in front of the camera
    # but well outside the distortion model's valid angular range; without
    # excluding it, cv2's distortion polynomial can map it to a wild pixel
    # value rather than simply extrapolating off-frame -- this reproduces a
    # real failure seen sweeping the VEST wall geometry through +/-90 deg.
    camera_matrix, dist_coeffs, rvec, tvec = _identity_camera()
    dist_coeffs = np.array([-0.33, 0.1427, 0.0, 0.0, -0.0326])  # real VEST distortion
    world = np.array([[0.0, 0.0, 500.0], [5000.0, 0.0, 500.0]])  # xn=10 for the second point
    uv, valid = project_points(world, rvec, tvec, camera_matrix, dist_coeffs)
    assert valid[0]
    assert not valid[1]


def test_project_points_max_normalized_radius_is_configurable():
    camera_matrix, dist_coeffs, rvec, tvec = _identity_camera()
    world = np.array([[750.0, 0.0, 500.0]])  # xn = 1.5, outside default 1.3 but inside 2.0
    _, valid_default = project_points(world, rvec, tvec, camera_matrix, dist_coeffs)
    _, valid_wide = project_points(world, rvec, tvec, camera_matrix, dist_coeffs, max_normalized_radius=2.0)
    assert not valid_default[0]
    assert valid_wide[0]


def test_sweep_toroidal_shape_and_single_theta_reduces_to_input_point():
    r = np.array([1.0])
    z = np.array([0.5])
    xyz = sweep_toroidal(r, z, np.array([0.0]))
    assert xyz.shape == (1, 3)
    np.testing.assert_allclose(xyz[0], [100.0, 0.0, 50.0])  # meters -> cm


def test_sweep_toroidal_multiple_theta_and_points():
    r = np.array([1.0, 2.0])
    z = np.array([0.0, 0.0])
    theta = np.array([0.0, np.pi / 2])
    xyz = sweep_toroidal(r, z, theta)
    assert xyz.shape == (4, 3)
    # theta=0: (r,0,0)*100; theta=pi/2: (0,r,0)*100
    np.testing.assert_allclose(xyz[:2], [[100.0, 0.0, 0.0], [200.0, 0.0, 0.0]], atol=1e-9)
    np.testing.assert_allclose(xyz[2:], [[0.0, 100.0, 0.0], [0.0, 200.0, 0.0]], atol=1e-9)


def test_toroidal_ring_matches_sweep_toroidal_single_point():
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = toroidal_ring(0.6, 0.1, theta)
    expected = sweep_toroidal(np.array([0.6]), np.array([0.1]), theta)
    np.testing.assert_allclose(ring, expected)


def test_extract_flux_surface_contours_finds_circle_at_known_radius():
    r0 = 0.5
    R = np.linspace(0.0, 1.0, 101)
    Z = np.linspace(-0.5, 0.5, 101)
    Rm, Zm = np.meshgrid(R, Z, indexing="ij")
    # psi_norm = (R-r0)^2 + Z^2 -> level 0.04 is a circle of radius 0.2 around (r0, 0)
    psi_axis = 0.0
    psi_boundary = 1.0
    psi_grid = (Rm - r0) ** 2 + Zm**2
    contours = extract_flux_surface_contours(psi_grid, R, Z, psi_axis, psi_boundary, [0.04])
    segments = contours[0.04]
    assert len(segments) >= 1
    r_pts, z_pts = segments[0]
    radii = np.hypot(r_pts - r0, z_pts)
    np.testing.assert_allclose(radii, 0.2, atol=0.02)


def test_extract_flux_surface_contours_rejects_degenerate_normalization():
    R = np.linspace(0, 1, 5)
    Z = np.linspace(0, 1, 5)
    psi_grid = np.zeros((5, 5))
    with pytest.raises(ValueError):
        extract_flux_surface_contours(psi_grid, R, Z, psi_axis=1.0, psi_boundary=1.0, levels_norm=[0.5])


def test_extract_flux_surface_contours_rejects_wrong_shape():
    R = np.linspace(0, 1, 5)
    Z = np.linspace(0, 1, 7)
    psi_grid = np.zeros((5, 5))
    with pytest.raises(ValueError):
        extract_flux_surface_contours(psi_grid, R, Z, psi_axis=0.0, psi_boundary=1.0, levels_norm=[0.5])


# --- Validation against the real calibration data ---
#
# The clicked port-corner pixels are packaged with the geometry
# (camera_visible/calib_points_<shot>.json, from calib_points_39915.json and
# the v11 MATLAB script of the VEST_Fast Camera_Diagnostics repository) and
# the landmarks are the CAD port apertures, so these tests need nothing from
# that repository at run time.  They confirm project_points reproduces each
# packaged pose's recorded reprojection error.


def _packaged(shot: int):
    import json

    from vaft.machine_mapping import resolve_geometry_asset
    from vaft.machine_mapping.camera_visible import camera_calibration_clicks, vest_port_corner_points

    with open(resolve_geometry_asset(f"camera_visible/pose_{shot}.json")) as handle:
        record = json.load(handle)
    clicks = camera_calibration_clicks(shot)
    return vest_port_corner_points(), np.asarray(clicks["image_uv"], dtype=float), record


def test_project_points_reproduces_the_recorded_reprojection_error_for_39915():
    world_pts, clicked, record = _packaged(39915)
    intrinsics = _load_camera_intrinsics()
    pose = _load_camera_pose(39915)
    uv, valid = project_points(
        world_pts, pose["rvec"], pose["tvec"], intrinsics["camera_matrix"], intrinsics["dist_coeffs"]
    )
    assert valid.all()
    errors = np.linalg.norm(uv - clicked, axis=1)
    assert errors.mean() == pytest.approx(record["reproj_mean_px"], abs=1e-6)
    assert errors.max() == pytest.approx(record["reproj_max_px"], abs=1e-6)
    # Within the click scatter of the original notebook calibration (3.5 px mean).
    assert errors.mean() < 4.0


def test_project_points_reproduces_the_undistorted_frame_self_consistency_for_34764():
    """The 34764 clicks sit on a MATLAB 'full' canvas: pinhole pixel = click + newOrigin."""
    import cv2

    world_pts, clicked_undistorted, record = _packaged(34764)
    intrinsics = _load_camera_intrinsics()
    pose = _load_camera_pose(34764)
    new_origin = np.array(record["newOrigin"], dtype=float)

    proj, _ = cv2.projectPoints(
        world_pts.astype(np.float64),
        pose["rvec"].reshape(3, 1),
        pose["tvec"].reshape(3, 1),
        intrinsics["camera_matrix"],
        np.zeros(5),  # undistorted frame -> zero distortion, as in the solve
    )
    errors = np.linalg.norm(proj.reshape(-1, 2) - (clicked_undistorted + new_origin), axis=1)
    assert errors.mean() == pytest.approx(record["reproj_mean_px"], abs=1e-6)
    assert errors.max() == pytest.approx(record["reproj_max_px"], abs=1e-6)
    assert errors.mean() < 4.0


def test_the_camera_landmarks_are_the_cad_port_apertures():
    """VEST's camera landmarks are the CAD bores of 2MR and 10MR, in the IMAS frame.

    Sixteen markers -- eight per port -- centred on each port's IMAS toroidal
    angle, spanning the 242 x 692 mm bore, centred on Z = 0, with the corners
    on the 0.800 m vessel cylinder the port tube opens into.
    """
    import numpy as np

    from vaft.machine_mapping.camera_visible import (
        CAMERA_LANDMARK_PORTS,
        PORT_APERTURE_HALF_HEIGHT_M,
        PORT_APERTURE_HALF_WIDTH_M,
        PORT_VESSEL_WALL_RADIUS_M,
        vest_port_corner_points,
    )
    from vaft.machine_mapping.registry import port_phi

    points = vest_port_corner_points()
    assert points.shape == (16, 3)
    assert CAMERA_LANDMARK_PORTS == ("2MR", "10MR")

    for k, name in enumerate(CAMERA_LANDMARK_PORTS):
        block = points[8 * k: 8 * (k + 1)]
        centre = block.mean(axis=0)
        assert np.angle(np.exp(1j * (np.arctan2(centre[1], centre[0]) - port_phi(name)))) == pytest.approx(0.0, abs=1e-9)
        # The four corners lie on the vessel cylinder.
        assert np.allclose(np.hypot(block[:4, 0], block[:4, 1]), PORT_VESSEL_WALL_RADIUS_M * 100.0)
        # Width across the port and height of the bore.
        assert np.linalg.norm(block[0] - block[3]) == pytest.approx(2 * PORT_APERTURE_HALF_WIDTH_M * 100.0)
        assert np.linalg.norm(block[0] - block[1]) == pytest.approx(2 * PORT_APERTURE_HALF_HEIGHT_M * 100.0)

    assert sorted(np.unique(np.round(points[:, 2], 9))) == pytest.approx(
        [-PORT_APERTURE_HALF_HEIGHT_M * 100.0, 0.0, PORT_APERTURE_HALF_HEIGHT_M * 100.0]
    )


def _synthetic_camera():
    """Packaged intrinsics and the shot-39915 pose: a geometry the lens model is fitted for."""
    import json

    import numpy as np

    from vaft.machine_mapping.pf_active import resolve_geometry_asset

    intrinsics = json.loads(resolve_geometry_asset("camera_visible/intrinsics.json").read_text(encoding="utf-8"))
    pose = json.loads(resolve_geometry_asset("camera_visible/pose_39915.json").read_text(encoding="utf-8"))
    camera_matrix = np.array([[intrinsics["fx"], 0.0, intrinsics["cx"]],
                              [0.0, intrinsics["fy"], intrinsics["cy"]], [0.0, 0.0, 1.0]])
    dist_coeffs = np.array([intrinsics[key] for key in ("k1", "k2", "p1", "p2", "k3")])
    return camera_matrix, dist_coeffs, np.array(pose["rvec"]), np.array(pose["tvec"])


def test_solve_camera_pose_recovers_a_pose_from_original_frame_clicks():
    import cv2
    import numpy as np

    from vaft.machine_mapping.camera_visible import vest_port_corner_points
    from vaft.process.camera_geometry import solve_camera_pose

    camera_matrix, dist_coeffs, rvec, tvec = _synthetic_camera()
    world = vest_port_corner_points()
    clicks, _ = cv2.projectPoints(world, rvec, tvec, camera_matrix, dist_coeffs)

    fit = solve_camera_pose(world, clicks.reshape(-1, 2), camera_matrix, dist_coeffs)
    assert fit.residual_px.max() < 1e-6
    assert fit.new_origin is None
    assert np.allclose(fit.rvec, rvec, atol=1e-6)
    assert np.allclose(fit.tvec, tvec, atol=1e-4)


def test_solve_camera_pose_recovers_the_canvas_offset_of_undistorted_clicks():
    import cv2
    import numpy as np

    from vaft.machine_mapping.camera_visible import vest_port_corner_points
    from vaft.process.camera_geometry import solve_camera_pose

    camera_matrix, dist_coeffs, rvec, tvec = _synthetic_camera()
    world = vest_port_corner_points()
    pinhole, _ = cv2.projectPoints(world, rvec, tvec, camera_matrix, np.zeros(5))
    offset = np.array([-662.5, -546.7])
    clicks = pinhole.reshape(-1, 2) - offset   # a MATLAB 'full' canvas: clicked + newOrigin = pinhole pixel

    fit = solve_camera_pose(world, clicks, camera_matrix, dist_coeffs, convention="undistorted_full")
    assert fit.residual_px.max() < 1e-4
    assert np.allclose(fit.new_origin, offset, atol=1e-3)
    assert np.allclose(fit.camera_centre_cm, solve_camera_pose(
        world, cv2.projectPoints(world, rvec, tvec, camera_matrix, dist_coeffs)[0].reshape(-1, 2),
        camera_matrix, dist_coeffs).camera_centre_cm, atol=1e-3)


def test_solve_camera_pose_rejects_unknown_conventions_and_short_inputs():
    import numpy as np

    from vaft.process.camera_geometry import solve_camera_pose

    camera_matrix, dist_coeffs, _, _ = _synthetic_camera()
    with pytest.raises(ValueError, match="convention"):
        solve_camera_pose(np.zeros((8, 3)), np.zeros((8, 2)), camera_matrix, dist_coeffs, convention="raw")
    with pytest.raises(ValueError, match="six"):
        solve_camera_pose(np.zeros((5, 3)), np.zeros((5, 2)), camera_matrix, dist_coeffs)
    with pytest.raises(ValueError, match="world points"):
        solve_camera_pose(np.zeros((8, 3)), np.zeros((7, 2)), camera_matrix, dist_coeffs)


@pytest.mark.parametrize("shot", [34764, 39915, 47518])
def test_packaged_poses_are_the_clicks_solved_against_the_cad_landmarks(shot):
    """Each packaged pose is reproducible from its packaged clicks, and puts the camera at 6MR."""
    import json

    import numpy as np

    from vaft.machine_mapping.camera_visible import calibrated_pose_from_clicks
    from vaft.machine_mapping.pf_active import resolve_geometry_asset

    packaged = json.loads(resolve_geometry_asset(f"camera_visible/pose_{shot}.json").read_text(encoding="utf-8"))
    solved = calibrated_pose_from_clicks(shot)

    assert np.allclose(solved["rvec"], packaged["rvec"], atol=1e-6)
    assert np.allclose(solved["tvec"], packaged["tvec"], atol=1e-4)
    assert packaged["reproj_mean_px"] < 4.5
    # The camera sits behind 6MR (IMAS phi = 180 deg) at about 1 m or 0.6 m.
    assert abs(((packaged["camera_phi_deg"] - 180.0 + 180.0) % 360.0) - 180.0) < 5.0
    assert abs(packaged["Z_height_m"]) < 0.02
