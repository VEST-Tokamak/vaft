"""Numerical machine-space contract, independent of successful rendering."""
import json

import numpy as np
import pytest

from vaft.plot.machine_geometry import MachineGeometry, machine_geometry_registry, machine_geometry_view, project_machine_geometry


def test_cartesian_convention_and_unknown_phi():
    point = MachineGeometry("test", "point", [2], [3], [np.pi / 2])
    np.testing.assert_allclose(point.xyz, [[0, 2, 3]], atol=1e-14)
    top = project_machine_geometry(point, "top")
    np.testing.assert_allclose([top.r[0], top.z[0]], [0, 2], atol=1e-14)
    unknown = MachineGeometry("test", "point", [2], [3])
    assert project_machine_geometry(unknown, "3d") is None
    assert project_machine_geometry(unknown, "camera") is None
    np.testing.assert_equal(project_machine_geometry(unknown, "rz").r, [2])
    assert not point.r.flags.writeable
    unknown_los = MachineGeometry("test", "line_of_sight", [1, 2], [0, 1])
    rz_vertices = project_machine_geometry(unknown_los, "rz")
    assert rz_vertices.kind == "points"
    assert "phi unknown" in rz_vertices.label


def test_los_is_cartesian_segment_not_linear_radius():
    los = MachineGeometry("test", "line_of_sight", [1, 1], [0, 0], [0, np.pi])
    rz = project_machine_geometry(los, "rz", samples_per_segment=3)
    np.testing.assert_allclose(rz.r, [1, 0, 1], atol=1e-14)
    assert "line_of_sight" in rz.label
    axis = MachineGeometry("test", "directed_axis", [1], [2], [0], direction_xyz=[0, 1, 0])
    result = project_machine_geometry(axis, "3d", axis_length=0.5, samples_per_segment=2)
    np.testing.assert_allclose(np.column_stack((result.x, result.y, result.z)), [[1, 0, 2], [1, .5, 2]])
    with pytest.raises(ValueError, match="unit vector"):
        MachineGeometry("test", "directed_axis", [1], [2], [0], direction_xyz=[0, 2, 0])


def test_camera_cm_conversion_and_invalid_gap():
    class Calibration:
        def project(self, xyz_cm):
            np.testing.assert_allclose(xyz_cm, [[100, 0, 0], [150, 0, 0], [200, 0, 0]])
            return np.array([[10, 20], [30, 40], [50, 60]]), np.array([True, False, True])
    record = MachineGeometry("test", "trajectory", [1, 2], [0, 0], [0, 0])
    result = project_machine_geometry(record, "camera", projection=Calibration(), samples_per_segment=3)
    np.testing.assert_allclose(result.r[[0, 2]], [10, 50])
    assert np.isnan(result.r[1]) and np.isnan(result.z[1])


def test_stored_coil_segments_preserved_including_gap_and_second_conductor():
    from vaft.ods_access import set_path
    data = {}
    for conductor in range(2):
        base = f"coils_non_axisymmetric.coil.0.conductor.{conductor}.elements"
        for axis, starts, ends in (("r", [1, 3], [2, 4]), ("z", [5, 7], [6, 8]), ("phi", [.1, .3], [.2, .4])):
            set_path(data, f"{base}.start_points.{axis}", starts)
            set_path(data, f"{base}.end_points.{axis}", ends)
    records = machine_geometry_registry(data)
    assert len(records) == 2
    for record in records:
        np.testing.assert_equal(record.r, [1, 2, np.nan, 3, 4])
        np.testing.assert_equal(record.phi, [.1, .2, np.nan, .3, .4])


def _gapped_coil_with_limiter():
    """A coil whose two stored elements do not touch, plus a minimal wall."""
    from vaft.ods_access import set_path
    data = {}
    base = "coils_non_axisymmetric.coil.0.conductor.0.elements"
    for axis, starts, ends in (("r", [1.0, 1.2], [1.1, 1.3]), ("z", [.1, .3], [.2, .4]), ("phi", [.1, .3], [.2, .4])):
        set_path(data, f"{base}.start_points.{axis}", starts)
        set_path(data, f"{base}.end_points.{axis}", ends)
    set_path(data, "coils_non_axisymmetric.coil.0.name", "GAPPED")
    set_path(data, "wall.description_2d.0.limiter.unit.0.outline.r", [.1, .8, .8, .1, .1])
    set_path(data, "wall.description_2d.0.limiter.unit.0.outline.z", [-1., -1., 1., 1., -1.])
    return data


def test_coil_gap_is_drawn_as_a_polyline_break_not_dropped():
    """A stored discontinuity is a NaN break in every projection, not a missing coil."""
    data = _gapped_coil_with_limiter()
    record, = machine_geometry_registry(data)
    for view in ("rz", "3d", "top"):
        layer = project_machine_geometry(record, view, samples_per_segment=3)
        assert layer is not None, view
        first = layer.x if view == "3d" else layer.r
        assert np.isnan(first).any() and np.isfinite(first).sum() >= 4, view
        assert len(machine_geometry_view(data, view).layers) == 1, view
    rz = project_machine_geometry(record, "rz", samples_per_segment=3)
    finite = rz.r[np.isfinite(rz.r)]
    np.testing.assert_allclose(finite[[0, -1]], [1.0, 1.3])

    class Calibration:
        def project(self, xyz_cm):
            assert np.isfinite(xyz_cm).all()
            return np.repeat([[10., 20.]], len(xyz_cm), axis=0), np.ones(len(xyz_cm), dtype=bool)
    camera = project_machine_geometry(record, "camera", projection=Calibration(), samples_per_segment=3)
    assert np.isnan(camera.r).any() and np.isfinite(camera.r).sum() >= 4

    # A coil with no stored height is still not drawable in a Z view.
    no_height = MachineGeometry("coils_non_axisymmetric", "coil_path", [1, 2], [np.nan, np.nan], [0, .1])
    assert project_machine_geometry(no_height, "rz") is None
    assert project_machine_geometry(no_height, "3d") is None
    assert project_machine_geometry(no_height, "top") is not None


def test_composed_machine_views_keep_gapped_coil_and_name_undrawable_cause():
    from vaft.ods_access import set_path
    from vaft.plot.backend.recipes import RECIPES
    data = _gapped_coil_with_limiter()
    for name, options in (("machine_geometry_poloidal", {}),
                          ("machine_geometry_poloidal", {"overlay": ("coils_non_axisymmetric",)}),
                          ("machine_geometry_topview", {}), ("machine_geometry3d", {})):
        model = RECIPES[name].builder(data, **options)
        assert any("coil" in layer.label.lower() or "GAPPED" in layer.label
                   for layer in model.layers), (name, options)
    # The explicit overlay of a stored-but-undrawable coil names that cause,
    # not an absent IDS.
    no_height = {}
    base = "coils_non_axisymmetric.coil.0.conductor.0.elements"
    for axis, starts, ends in (("r", [1., 1.1], [1.1, 1.2]), ("z", [np.nan] * 2, [np.nan] * 2), ("phi", [.1, .2], [.2, .3])):
        set_path(no_height, f"{base}.start_points.{axis}", starts)
        set_path(no_height, f"{base}.end_points.{axis}", ends)
    with pytest.raises(ValueError, match="coils_non_axisymmetric.*stored but") as excinfo:
        RECIPES["machine_geometry_poloidal"].builder(no_height, overlay=("coils_non_axisymmetric",))
    assert "are present" not in str(excinfo.value)
    with pytest.raises(ValueError, match="none of the poloidal machine geometry IDS"):
        RECIPES["machine_geometry_poloidal"].builder({}, overlay=("coils_non_axisymmetric",))


def test_small_fixture_sources_and_reflected_chord():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    data = unified_diagnostics_fixture()
    manifest = unified_diagnostics_manifest()
    before = set(data.flat())
    records = machine_geometry_registry(data, manifest=manifest)
    assert set(data.flat()) == before
    assert {record.family for record in records} == {"thomson_scattering", "charge_exchange", "langmuir_probes", "interferometer", "soft_x_rays", "coils_non_axisymmetric", "ec_launchers", "nbi",
                                                    "flux_loop", "b_field_pol_probe", "camera_visible", "spectrometer_uv",
                                                    "helicity_injection", "movable_limiter", "nbi_see", "mach_probe"}
    chords = [record for record in records if record.family == "interferometer"]
    assert [record.r.size for record in chords] == [3, 2]
    assert [next(iter(json.loads(record.provenance_json)["sources"])) for record in chords] == [
        "interferometer_94ghz", "interferometer_282ghz"
    ]
    for record in records:
        provenance = json.loads(record.provenance_json)
        assert provenance["physical_discharge"] is False
        assert provenance["geometry_reference"]["source_shot"] == 39915
        assert provenance["sources"]
        if record.family == "charge_exchange":
            assert record.semantic == "point" and record.phi is None
    assert machine_geometry_registry({}, families=("interferometer",)) == ()
    with pytest.raises(ValueError, match="unsupported"):
        machine_geometry_registry({}, families=("unknown_geometry",))


def test_fixture_derived_paths_and_sources_are_numerically_consistent():
    import hashlib
    from pathlib import Path
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.machine_mapping.ec_launchers import resolve_ec_launcher_geometry
    from vaft.machine_mapping.coils_non_axisymmetric_geometry import load_vest_3d_coil_config
    data = unified_diagnostics_fixture()
    manifest = unified_diagnostics_manifest()
    records = machine_geometry_registry(data, manifest=manifest)
    laser, = (record for record in records if record.family == "thomson_scattering" and record.semantic == "trajectory")
    sites = [record for record in records if record.family == "thomson_scattering"
             and record.semantic == "point" and record.phi is not None]
    assert len(sites) == 5
    origin, end = laser.xyz[:, :2]
    along = end - origin
    for site in sites:
        offset = site.xyz[0, :2] - origin
        fraction = float(np.dot(offset, along) / np.dot(along, along))
        assert 0 <= fraction <= 1
        np.testing.assert_allclose(offset, fraction * along, atol=1e-12)
        geometry = json.loads(site.provenance_json)["sources"]["thomson_scattering"]["toroidal_geometry"]
        assert geometry["value_kind"].startswith("derived")
    unresolved = [record.label for record in records
                  if record.family == "thomson_scattering" and record.phi is None]
    assert unresolved == ["Polychrometer 6", "Polychrometer 7"]

    probes = [record for record in records if record.family == "langmuir_probes"]
    np.testing.assert_allclose([np.rad2deg(probe.phi[0]) for probe in probes], [30, 240])
    assert all(record.phi is None for record in records if record.family == "charge_exchange")
    assert manifest["sources"]["charge_exchange"]["toroidal_geometry"]["view_port_phi_deg_imas"] == 240

    coil, = (record for record in records if record.family == "coils_non_axisymmetric")
    original = load_vest_3d_coil_config(coil_sets=["MID"])["MID"].filaments[0].points_xyz
    # Each stored element includes both endpoints; no simplified or fabricated loop.
    np.testing.assert_allclose(coil.xyz[::2], original[:-1], atol=1e-12)
    np.testing.assert_allclose(coil.xyz[1::2], original[1:], atol=1e-12)
    assert json.loads(coil.provenance_json)["sources"]["coil_filament_model"]["model_reference_shot"] == 48226

    ec = resolve_ec_launcher_geometry(39915)
    ec_axis, = (record for record in records if record.family == "ec_launchers" and record.semantic == "directed_axis")
    np.testing.assert_allclose([ec_axis.r[0], ec_axis.z[0], ec_axis.phi[0]], [ec["r"], ec["z"], ec["phi"]])
    kr, kphi, kz = ec["direction"]
    phi = ec["phi"]
    np.testing.assert_allclose(ec_axis.direction_xyz, [kr * np.cos(phi) - kphi * np.sin(phi), kr * np.sin(phi) + kphi * np.cos(phi), kz])
    assert "provisional" in json.loads(ec_axis.provenance_json)["value_kind"]

    nbi_axis, = (record for record in records if record.family == "nbi" and record.semantic == "trajectory")
    nbi_source, = (record for record in records if record.family == "nbi" and record.semantic == "point")
    source, aperture, tangent = nbi_axis.xyz
    np.testing.assert_allclose(source, nbi_source.xyz[0])
    np.testing.assert_allclose(nbi_axis.z, 0.0)
    nbi_provenance = json.loads(nbi_axis.provenance_json)
    assert "source_shot" not in nbi_provenance["sources"]["nbi_model"]
    assert "not as-built" in nbi_provenance["value_kind"]

    direction = (tangent - source) / 2.625867
    np.testing.assert_allclose(np.linalg.norm(direction), 1.0, atol=1e-10)
    np.testing.assert_allclose(aperture, source + 1.8 * direction, atol=1e-10)
    np.testing.assert_allclose(np.hypot(*tangent[:2]), 0.22129, atol=1e-10)
    np.testing.assert_allclose(np.dot(tangent, direction), 0.0, atol=1e-10)
    assert np.cross(source, direction)[2] < 0

    from vaft.machine_mapping.registry import port_phi
    incoming_distance = 2.625867 - np.sqrt(0.8**2 - 0.22129**2)
    crossing = source + incoming_distance * direction
    np.testing.assert_allclose(crossing[:2], 0.8 * np.array([np.cos(port_phi("2MR")), np.sin(port_phi("2MR"))]), atol=1e-10)

    projected = project_machine_geometry(nbi_axis, "top", axis_length=0.25, samples_per_segment=2)
    np.testing.assert_allclose([projected.r[-1], projected.z[-1]], tangent[:2], atol=1e-10)
    assert manifest["camera_calibration_reference"]["camera_shot"] == 39915
    from vaft.machine_mapping.camera_visible import calibrated_optical_axis
    axis, = (record for record in records if record.family == "camera_visible")
    center, direction = calibrated_optical_axis(39915)
    np.testing.assert_allclose(axis.xyz[0], center, atol=1e-14)
    np.testing.assert_allclose(axis.direction_xyz, direction, atol=1e-14)
    from vaft.omas.process_wrapper import camera_projection_for
    camera = camera_projection_for(39915)
    site = sites[0]
    pixels, valid = camera.project(site.xyz * 100.0)
    view = project_machine_geometry(site, "camera", projection=camera)
    assert valid[0]
    np.testing.assert_allclose([view.r[0], view.z[0]], pixels[0])
    data_root = Path(__file__).parents[1] / "vaft/data"
    for source in manifest["geometry_sources"].values():
        assert hashlib.sha256((data_root / source["source_artifact"]).read_bytes()).hexdigest() == source["source_sha256"]


def test_four_views_share_family_selection_and_composite_notice():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.omas.process_wrapper import camera_projection_for
    data = unified_diagnostics_fixture()
    manifest = unified_diagnostics_manifest()
    selected = ("thomson_scattering", "interferometer", "coils_non_axisymmetric", "nbi")
    camera = camera_projection_for(39915)
    for view in ("rz", "top", "3d", "camera"):
        model = machine_geometry_view(data, view, families=selected, manifest=manifest,
                                      projection=camera if view == "camera" else None)
        assert "Cross-shot composite" in model.title
        # One wording for every view (marker, shared title, camera view):
        # the composite line and the projection-onto-reference line, nothing else.
        assert "projected onto geometry reference shot 39915" in model.title
        assert model.title.count("39915") == 1
        assert model.layers
        if view == "3d":
            assert {layer.group.split("/")[0] for layer in model.layers} == set(selected)
        elif view == "camera":
            assert any("Thomson derived laser chord" in layer.label for layer in model.layers)
            assert any("Interferometer LOS" in layer.label for layer in model.layers)
        else:
            assert any("NBI model" in layer.label for layer in model.layers)
            if view == "rz":
                assert any("3-D coil filament (R-Z projection)" in layer.label for layer in model.layers)
    with pytest.raises(ValueError, match="calibrated"):
        machine_geometry_view(data, "camera", families=selected, manifest=manifest)
    assert "Cross-shot composite" in machine_geometry_view(data, "rz", families=selected).title
    probes = machine_geometry_view(data, "top", families=("langmuir_probes",),
                                   manifest=manifest).layers
    assert len(probes) == 2
    np.testing.assert_allclose(np.rad2deg(np.arctan2([probe.z[0] for probe in probes],
                                                    [probe.r[0] for probe in probes])) % 360, [30, 240])


def test_incomplete_reflection_is_omitted_not_downgraded_to_two_point_los():
    from vaft.ods_access import set_path
    data = {}
    for endpoint in ("first_point", "second_point", "third_point"):
        base = f"interferometer.channel.0.line_of_sight.{endpoint}"
        for coordinate, value in (("r", 1.0), ("z", 0.0)):
            set_path(data, f"{base}.{coordinate}", value)
        if endpoint != "third_point":
            set_path(data, f"{base}.phi", 0.5)
    assert machine_geometry_registry(data, families=("interferometer",)) == ()


def test_native_imas_and_omas_coordinate_equivalence():
    imas = pytest.importorskip("imas")
    from omas import ODS
    from vaft.imas.access import IDSEntry
    native = imas.IDSFactory(version="3.41.0").new("interferometer")
    native.channel.resize(1)
    ods = ODS(consistency_check=False)
    for endpoint, values in (("first_point", (1, .2, .3)), ("second_point", (2, .4, .5)), ("third_point", (3, .6, .7))):
        for coordinate, value in zip(("r", "z", "phi"), values):
            setattr(getattr(native.channel[0].line_of_sight, endpoint), coordinate, value)
            ods[f"interferometer.channel.0.line_of_sight.{endpoint}.{coordinate}"] = value
    left, = machine_geometry_registry(ods)
    right, = machine_geometry_registry(IDSEntry({"interferometer": native}))
    np.testing.assert_array_equal(left.xyz, right.xyz)
    for view in ("rz", "top", "3d"):
        a = project_machine_geometry(left, view)
        b = project_machine_geometry(right, view)
        for coordinate in (("x", "y", "z") if view == "3d" else ("r", "z")):
            np.testing.assert_array_equal(getattr(a, coordinate), getattr(b, coordinate))


def test_stored_ec_ids_keeps_real_phi_and_steering_without_time_guess():
    from omas import ODS
    from vaft.machine_mapping.ec_launchers import (
        ec_launchers_geometry, ec_launchers_static, resolve_ec_launcher_geometry,
    )
    source = resolve_ec_launcher_geometry(39915)
    data = ODS(consistency_check=False)
    ec_launchers_static(data)
    ec_launchers_geometry(data, source, [.1, .2, .3])
    point, axis = machine_geometry_registry(data, families=("ec_launchers",))
    assert point.semantic == "point" and axis.semantic == "directed_axis"
    np.testing.assert_allclose(point.xyz[0], axis.xyz[0])
    np.testing.assert_allclose(axis.direction_xyz, [-np.cos(source["phi"]), -np.sin(source["phi"]), 0])
    # A moving launcher cannot be collapsed onto an arbitrary first sample.
    data["ec_launchers.beam.0.launching_position.phi"] = [source["phi"], source["phi"] + .1, source["phi"]]
    remaining, = machine_geometry_registry(data, families=("ec_launchers",))
    assert remaining.semantic == "point" and remaining.phi is None
    assert project_machine_geometry(remaining, "top") is None


def test_vest_mapped_thomson_chord_requires_matching_stored_phi_and_source_shot():
    from vaft.ods_access import set_path
    from vaft.machine_mapping.thomson_scattering import laser_chord_positions, scattering_volume_phi

    data = {}
    set_path(data, "dataset_description.data_entry.machine", "VEST")
    set_path(data, "dataset_description.data_entry.pulse", 48224)
    for index, radius in enumerate((0.475, 0.425)):
        base = f"thomson_scattering.channel.{index}.position"
        for coordinate, value in (("r", radius), ("z", 0.0), ("phi", scattering_volume_phi(radius))):
            set_path(data, f"{base}.{coordinate}", value)
    records = machine_geometry_registry(data, families=("thomson_scattering",))
    laser, = (record for record in records if record.semantic == "trajectory")
    np.testing.assert_allclose(np.column_stack((laser.r, laser.z, laser.phi)), laser_chord_positions())
    provenance = json.loads(laser.provenance_json)
    assert provenance["data_shot"] == 48224
    assert "source_shot" not in provenance["sources"]["thomson_port_map"]
    assert "not surveyed" in provenance["sources"]["thomson_port_map"]["value_kind"]
    set_path(data, "thomson_scattering.channel.0.position.phi", 0.0)
    assert all(record.semantic != "trajectory" for record in machine_geometry_registry(data, families=("thomson_scattering",)))


def test_public_machine_views_use_fixture_registry_and_composite_notice():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.omas.entries import normalize_entries
    from vaft.plot.backend.recipes import build_model

    data = unified_diagnostics_fixture()
    manifest = unified_diagnostics_manifest()
    families = ("thomson_scattering", "ec_launchers", "nbi")
    names = ("machine_geometry_poloidal", "machine_geometry_topview", "machine_geometry3d")
    for name in names:
        bare = build_model(name, normalize_entries(data))
        assert "Cross-shot composite" in bare.title
        if name == "machine_geometry3d":
            assert not any(layer.group == "equilibrium/boundary" for layer in bare.layers)
        if name == "machine_geometry_topview":
            assert not any("Plasma" in layer.label for layer in bare.layers)
    for name, view in zip(names, ("rz", "top", "3d")):
        public = build_model(name, normalize_entries(data), geometry_manifest=manifest,
                             geometry_families=families)
        shared = machine_geometry_view(data, view, manifest=manifest, families=families)
        assert "Cross-shot composite" in public.title
        if view == "top":
            assert not any("Plasma" in layer.label for layer in public.layers)
        if view == "3d":
            assert not any(layer.group == "equilibrium/boundary" for layer in public.layers)
        labelled = [layer for layer in public.layers if layer.label in {item.label for item in shared.layers if item.label}]
        assert len(labelled) == len([item for item in shared.layers if item.label])
        for layer, expected in zip(labelled, (item for item in shared.layers if item.label)):
            if view == "3d":
                np.testing.assert_allclose([layer.x[0], layer.y[0], layer.z[0]],
                                           [expected.x[0], expected.y[0], expected.z[0]])
            else:
                np.testing.assert_allclose([layer.r[0], layer.z[0]], [expected.r[0], expected.z[0]])


def test_shared_machine_view_api_uses_the_same_families_and_coordinates():
    from omas import ODS
    from vaft.plot import extract_machine_geometry, plot_machine_geometry

    ods = ODS()
    ods["barometry.gauge.0.name"] = "Pressure channel"
    ods["barometry.gauge.0.position.r"] = 0.7
    ods["barometry.gauge.0.position.z"] = 0.2
    ods["barometry.gauge.0.position.phi"] = np.pi / 2
    ods["thomson_scattering.channel.0.name"] = "R-Z only"
    ods["thomson_scattering.channel.0.position.r"] = 0.6
    ods["thomson_scattering.channel.0.position.z"] = -0.1

    rz = extract_machine_geometry(ods, view="2d")
    top = extract_machine_geometry(ods, view="topview")
    scene = extract_machine_geometry(ods, view="3d")
    assert {layer.label for layer in rz.layers} == {"Pressure gauges", "Thomson channel sites"}
    [point] = top.layers
    [point3d] = scene.layers
    assert point.label == point3d.label == "Pressure gauges"
    np.testing.assert_allclose([point.r[0], point.z[0]], [0.0, 0.7], atol=1e-12)
    np.testing.assert_allclose([point3d.x[0], point3d.y[0], point3d.z[0]], [0.0, 0.7, 0.2], atol=1e-12)

    figure, axes = plot_machine_geometry(ods, view="topview", geometry_families="barometry", show=False)
    assert len(axes.get_lines()) == 1
    assert axes.get_lines()[0].get_label() == "Pressure gauges"
    import matplotlib.pyplot as plt
    plt.close(figure)

    with pytest.raises(ValueError, match="unknown machine geometry view"):
        extract_machine_geometry(ods, view="side")


def test_shared_machine_topview_projects_the_3d_pf_coil_rings():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.plot import extract_machine_geometry

    ods = unified_diagnostics_fixture()
    options = {"geometry_manifest": unified_diagnostics_manifest(), "geometry_families": ()}
    top = extract_machine_geometry(ods, view="topview", **options)
    scene = extract_machine_geometry(ods, view="3d", **options)

    expected = {round(float(np.hypot(layer.x[0], layer.y[0])), 9)
                for layer in scene.layers if layer.group.startswith("machine/pf_active/")}
    projected = {round(float(np.hypot(layer.r[0], layer.z[0])), 9)
                 for layer in top.layers if layer.style.get("color") == "feature:coil"}
    assert expected
    assert expected == projected

@pytest.mark.parametrize("shot", [34764, 39915])
def test_fast_camera_axis_is_shot_scoped_and_reprojects_to_principal_point(shot):
    from omas import ODS

    from vaft.data import data_path
    from vaft.omas.process_wrapper import camera_projection_for

    data = ODS()
    data["dataset_description.data_entry.machine"] = "VEST"
    data["dataset_description.data_entry.pulse"] = shot
    family = ("camera_visible",)
    axis, = machine_geometry_registry(data, families=family)
    assert axis.semantic == "directed_axis"
    assert json.loads(axis.provenance_json)["source_shot"] == shot
    assert axis.xyz[0, 0] < -0.8
    assert axis.direction_xyz[0] > 0.99
    depths = np.array([0.3, 0.6, 1.2])
    points = axis.xyz + depths[:, None] * axis.direction_xyz
    # Project through the shipped calibration, whose horizontal frame is
    # still the legacy one, i.e. (x, y)_native = (-y, x)_IMAS.
    camera = camera_projection_for(shot)
    pose = json.loads(data_path(f"geometry/camera_visible/pose_{shot}.json").read_text(encoding="utf-8"))
    if "world_frame" not in pose:
        points = points[:, [1, 0, 2]] * [-1, 1, 1]
    pixels, valid = camera.project(points * 100.0)
    assert valid.all()
    np.testing.assert_allclose(pixels, np.tile(camera.camera_matrix[:2, 2], (3, 1)), atol=1e-9)
    assert all(machine_geometry_view(data, view, families=family).layers for view in ("rz", "top", "3d"))
    data["dataset_description.data_entry.pulse"] = 47518
    assert machine_geometry_registry(data, families=family) == ()


def test_filterscope_schematic_ports_and_shot_settings():
    from omas import ODS

    from vaft.machine_mapping.spectrometer_uv import resolve_filterscope_geometry

    data = ODS()
    data["dataset_description.data_entry.machine"] = "VEST"
    family = ("spectrometer_uv",)
    for shot, phis in ((40530, [210]), (41646, [270, 90]), (46642, [180])):
        data["dataset_description.data_entry.pulse"] = shot
        records = [record for record in machine_geometry_registry(data, families=family)
                   if record.semantic == "trajectory"]
        np.testing.assert_allclose([np.rad2deg(record.phi[0]) for record in records], phis)
        assert all(project_machine_geometry(record, "3d") is not None for record in records)
        assert all("schematic" in record.label for record in records)

    data["dataset_description.data_entry.pulse"] = 40531
    record, *estimates = (
        record for record in machine_geometry_registry(data, families=family)
        if record.semantic == "trajectory"
    )
    assert record.phi is None and project_machine_geometry(record, "top") is None
    np.testing.assert_allclose([np.rad2deg(estimate.phi[0]) for estimate in estimates], [270, 90])
    assert all(json.loads(estimate.provenance_json)["port"] is None for estimate in estimates)
    assert all("estimate" in estimate.label for estimate in estimates)
    assert project_machine_geometry(record, "rz").kind == "polyline"
    assert json.loads(record.provenance_json)["candidate_ports"] == ["3B6", "9B6"]
    assert "hr4000_reader_40531" in json.loads(record.provenance_json)["sources"]
    assert "hr4000_reader_40531" not in resolve_filterscope_geometry(40527)["observation_sources"]

    for shot, target_z in ((46967, 0.7 * np.tan(np.deg2rad(14))),
                           (46960, -0.7 * np.tan(np.deg2rad(14))),
                           (46969, 0.10), (46957, 0.0)):
        data["dataset_description.data_entry.pulse"] = shot
        estimate, = machine_geometry_registry(data, families=family)
        np.testing.assert_allclose(estimate.z, [0, target_z])
        np.testing.assert_allclose(estimate.phi, [np.pi, np.pi])
        provenance = json.loads(estimate.provenance_json)
        assert provenance["port"] is None and provenance["assumed_port"] == "6MR"
        assert "estimate" in estimate.label
    data["dataset_description.data_entry.pulse"] = 46968
    assert machine_geometry_registry(data, families=family) == ()
    zero_height = resolve_filterscope_geometry(46931)["adjustment"]
    zero_angle = resolve_filterscope_geometry(46966)["adjustment"]
    assert zero_height["reported_z_m"] == 0 and "angle_deg" not in zero_height
    assert zero_angle["angle_deg"] == 0 and "reported_z_m" not in zero_angle
    assert resolve_filterscope_geometry(46968)["adjustment"] is None


def test_filterscope_reference_vertical_paths_are_visible_in_top_view():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest

    data = unified_diagnostics_fixture()
    manifest = unified_diagnostics_manifest()
    model = machine_geometry_view(data, "top", families=("spectrometer_uv",), manifest=manifest)
    assert len(model.layers) == 4
    assert sum(layer.kind == "points" for layer in model.layers) == 3
    assert any("HR4000 5T6" in layer.label for layer in model.layers)
    assert all("schematic" in layer.label for layer in model.layers)


def test_filterscope_survey_fov_uses_the_source_shots_and_only_projects_to_rz():
    from omas import ODS

    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.machine_mapping.spectrometer_uv import resolve_filterscope_geometry

    data = ODS()
    data["dataset_description.data_entry.machine"] = "VEST"
    family = ("spectrometer_uv",)
    for shot, key, slide, port, candidates in (
        (40529, "middle_survey", 7, None, ["6MR"]),
        (40530, "top_survey", 9, "5T6", []),
        (40531, "bottom_survey", 8, None, ["3B6", "9B6"]),
    ):
        data["dataset_description.data_entry.pulse"] = shot
        fov, = (record for record in machine_geometry_registry(data, families=family)
                if record.semantic == "poloidal_field_of_view")
        project = project_machine_geometry(fov, "rz")
        assert project.kind == "polygon"
        configured = resolve_filterscope_geometry(shot)["survey_fields_of_view"][key]
        np.testing.assert_allclose(np.column_stack((project.r, project.z)), configured["polygon_m"])
        assert fov.phi is None
        assert all(project_machine_geometry(fov, view) is None for view in ("top", "3d", "camera"))
        provenance = json.loads(fov.provenance_json)
        assert (provenance["source_shot"], provenance["slide"], provenance["port"]) == (shot, slide, port)
        assert provenance["candidate_ports"] == candidates
        assert len(provenance["sources"]["helium_survey"]["sha256"]) == 64
        assert provenance["toroidal_estimate"]["status"] == "illustrative_assumption"
        assert provenance["toroidal_estimate"]["half_angle_rad"] == np.deg2rad(5)

    for shot in (40526, 40527, 46642, 46967):
        data["dataset_description.data_entry.pulse"] = shot
        assert all(record.semantic != "poloidal_field_of_view"
                   for record in machine_geometry_registry(data, families=family))

    composite = machine_geometry_view(
        unified_diagnostics_fixture(), "rz", families=family, manifest=unified_diagnostics_manifest(),
    )
    assert sum(layer.kind == "polygon" for layer in composite.layers) == 3


def test_engineering_positions_keep_reference_poses_out_of_shot_data():
    from omas import ODS

    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest

    families = ("helicity_injection", "movable_limiter")
    guns = machine_geometry_registry(
        unified_diagnostics_fixture(), families=families, manifest=unified_diagnostics_manifest(),
    )
    first, opposite, *tiles = guns
    for record, port, phi in zip((first, opposite), ("5L6", "11L6"), (225, 45)):
        np.testing.assert_allclose(np.rad2deg(record.phi), [phi])
        assert json.loads(record.provenance_json)["mount_port"] == port
        assert all(project_machine_geometry(record, view) is not None for view in ("rz", "top", "3d"))
    np.testing.assert_allclose([first.z[0], opposite.z[0]], [-.964, -.964])
    assert len(tiles) == 2
    for record in tiles:
        assert record.semantic == "surface_outline"
        assert json.loads(record.provenance_json)["feedthrough_port"] == "5MU10"
        assert all(project_machine_geometry(record, view).kind == "polyline"
                   for view in ("rz", "top", "3d"))
        np.testing.assert_allclose(record.xyz[0], [.74 * np.cos(np.deg2rad(210)),
                                                  .74 * np.sin(np.deg2rad(210)), -.06])
        np.testing.assert_allclose(np.linalg.norm(record.xyz[1] - record.xyz[0]), .160)
        np.testing.assert_allclose(np.nanmax(record.z) - np.nanmin(record.z), .120)

    data = ODS()
    data["dataset_description.data_entry.machine"] = "VEST"
    for shot, expected in ((13768, (.25, -.804)), (25216, (.30, -.80)),
                           (44352, (.27, -.84)), (44353, (.27, -.89))):
        data["dataset_description.data_entry.pulse"] = shot
        point, = machine_geometry_registry(data, families=families)
        np.testing.assert_allclose([point.r[0], point.z[0]], expected)
        assert point.phi is None
        assert project_machine_geometry(point, "top") is None
    data["dataset_description.data_entry.pulse"] = 48790
    assert machine_geometry_registry(data, families=families) == ()


def test_ec_launch_hypotheses_are_explicit_and_respect_shot_bounds():
    from omas import ODS

    data = ODS()
    data["dataset_description.data_entry.machine"] = "VEST"
    data["dataset_description.data_entry.pulse"] = 44261
    records = machine_geometry_registry(data, families=("ec_launcher_hypotheses",))
    assert len(records) == 7
    np.testing.assert_allclose(np.rad2deg([record.phi[0] for record in records]),
                               [330, 240, 210, 150, 120, 30, 0])
    for record in records:
        source = json.loads(record.provenance_json)
        assert source["value_kind"] == "launch hypothesis"
        assert source["fields"]["r_m"]["status"] == "assumed"
        assert source["fields"]["z_m"]["status"] == "documented"
        np.testing.assert_allclose(record.direction_xyz, [-np.cos(record.phi[0]), -np.sin(record.phi[0]), 0])
    assert all(record.family != "ec_launcher_hypotheses" for record in machine_geometry_registry(data))
    data["dataset_description.data_entry.pulse"] = 44305
    assert machine_geometry_registry(data, families=("ec_launcher_hypotheses",)) == ()


def test_gas_injection_plot_reads_existing_pipe_exit_geometry():
    from omas import ODS

    from vaft.machine_mapping.gas_injection import gas_injection_static

    data = ODS()
    gas_injection_static(data)
    records = machine_geometry_registry(data, families=("gas_injection",))
    np.testing.assert_allclose([record.r[0] for record in records], [.40, .13, .17])
    np.testing.assert_allclose(np.rad2deg([record.phi[0] for record in records]), [270, 240, 180])


def test_see_schematic_axis_and_cad_feedthrough_are_distinct_references():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.machine_mapping.engineering_geometry import resolve_see_detector_geometry

    see = resolve_see_detector_geometry()
    data = unified_diagnostics_fixture()
    assert machine_geometry_registry(data, families=("nbi_see",)) == ()
    detector, axis, feedthrough = machine_geometry_registry(
        data, families=("nbi_see",), manifest=unified_diagnostics_manifest(),
    )
    np.testing.assert_allclose([detector.r[0], detector.z[0]], [.80, 0], atol=.005)
    np.testing.assert_allclose(np.rad2deg(detector.phi), [150], atol=1)
    np.testing.assert_allclose([feedthrough.r[0], feedthrough.z[0]], [.8364, .36])
    np.testing.assert_allclose(np.rad2deg(feedthrough.phi), [210])
    assert see["aperture"]["schematic_nbi_port_distance_m"] == pytest.approx(1.50, abs=.04)
    axis_end = axis.xyz[0] + axis.direction_xyz * see["aperture"]["schematic_nbi_port_distance_m"]
    assert np.rad2deg(np.arctan2(axis_end[1], axis_end[0])) % 360 == pytest.approx(300)
    assert all(project_machine_geometry(record, "3d") is not None for record in (detector, axis, feedthrough))
    assert all(json.loads(record.provenance_json)["internal_cable_route"] is None
               for record in (detector, axis, feedthrough))


def test_mach_probe_mount_and_shot_settings_do_not_invent_tip_coordinates():
    from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
    from vaft.machine_mapping.engineering_geometry import resolve_mach_probe_settings

    data = unified_diagnostics_fixture()
    mount, = machine_geometry_registry(
        data, families=("mach_probe",), manifest=unified_diagnostics_manifest(),
    )
    np.testing.assert_allclose([mount.r[0], mount.z[0], np.rad2deg(mount.phi[0])], [.8364, .360, 240])
    assert project_machine_geometry(mount, "3d").kind == "points"
    assert machine_geometry_registry(data, families=("mach_probe",)) == ()
    setting = resolve_mach_probe_settings(10391)
    assert setting["insertion_m"] == .10
    assert setting["reported_rotation_deg"] == 60
    assert setting["daq"]["channels"] == {"upstream": 221, "downstream": 222}
    assert setting["distance_datum"] is None and setting["rotation_frame"] is None
    assert setting["instrument"]["tip_directions_xyz"] is None
    assert resolve_mach_probe_settings(10410)["reported_pitch_deg"] == 30
    assert resolve_mach_probe_settings(10390) is None
