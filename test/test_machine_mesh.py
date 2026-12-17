"""Surface meshes of machine hardware: sections, merging, IMAS GGD and VTK."""

from __future__ import annotations

import numpy as np
import pytest

from vaft.process.machine_mesh import (
    SurfaceMesh,
    merge_meshes,
    read_wall_description_ggd,
    toroidal_section,
    transform_mesh,
    write_vtk_polydata,
    write_wall_description_ggd,
)


def _cylinder(radius: float, z0: float, z1: float, n: int, name: str) -> SurfaceMesh:
    """A side wall of revolution: ``n`` facets around, one band high."""
    phi = np.linspace(0.0, 2 * np.pi, n, endpoint=False) + np.pi / n   # no vertex on phi = 0
    ring = np.column_stack([radius * np.cos(phi), radius * np.sin(phi)])
    vertices = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)])])
    triangles = []
    for k in range(n):
        a, b = k, (k + 1) % n
        triangles += [[a, b, n + b], [a, n + b, n + a]]
    return SurfaceMesh(vertices, np.array(triangles), np.zeros(2 * n, dtype=int), (name,),
                       provenance={"source": "synthetic"})


def test_a_cylinder_cut_at_any_angle_is_a_vertical_line_at_its_facet_radius():
    n = 72
    mesh = _cylinder(0.8, -0.5, 0.5, n, "vessel/wall")
    for phi in (0.0, 0.7, np.pi, 4.0):
        lines = toroidal_section(mesh, phi)
        assert len(lines) == 1
        r, z = lines[0][:, 0], lines[0][:, 1]
        # Facet chord sits between the inscribed and circumscribed radius.
        assert 0.8 * np.cos(np.pi / n) - 1e-12 <= r.min() <= r.max() <= 0.8 + 1e-12
        assert z.min() == pytest.approx(-0.5) and z.max() == pytest.approx(0.5)


def test_the_far_half_plane_is_not_returned():
    mesh = _cylinder(0.8, -0.5, 0.5, 72, "vessel/wall")
    for line in toroidal_section(mesh, np.pi / 2):
        assert (line[:, 0] > 0).all()


def test_merge_select_and_transform_keep_components_apart():
    outer = _cylinder(0.8, -0.5, 0.5, 36, "vessel/wall")
    inner = _cylinder(0.2, -0.6, 0.6, 24, "centre_stack")
    both = merge_meshes([outer, inner])
    assert both.component_names == ("vessel/wall", "centre_stack")
    assert both.n_triangles == outer.n_triangles + inner.n_triangles
    vessel = both.select("vessel")
    assert vessel.component_names == ("vessel/wall",)
    assert np.allclose(np.hypot(vessel.vertices_m[:, 0], vessel.vertices_m[:, 1]), 0.8)

    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = transform_mesh(inner, turn, [0.0, 0.0, 0.1], scale=2.0)
    assert np.allclose(np.hypot(moved.vertices_m[:, 0], moved.vertices_m[:, 1]), 0.4)
    assert moved.vertices_m[:, 2].max() == pytest.approx(1.3)
    with pytest.raises(ValueError, match="proper rotation"):
        transform_mesh(inner, np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0])


def test_invalid_meshes_are_refused():
    with pytest.raises(ValueError, match="vertex"):
        SurfaceMesh(np.zeros((3, 3)), [[0, 1, 3]], [0], ("a",))
    with pytest.raises(ValueError, match="component"):
        SurfaceMesh(np.zeros((3, 3)), [[0, 1, 2]], [1], ("a",))


def test_wall_description_ggd_round_trips():
    from omas import ODS

    mesh = merge_meshes([_cylinder(0.8, -0.5, 0.5, 8, "vessel/wall"), _cylinder(0.2, -0.6, 0.6, 6, "centre_stack")],
                        provenance={"source": "synthetic", "tool": "test"})
    ods = ODS()
    write_wall_description_ggd(ods, mesh, description_index=0)
    space = ods["wall.description_ggd.0.grid_ggd.0.space.0"]
    assert list(space["coordinates_type"]) == [1, 2, 3]
    assert ods["wall.description_ggd.0.grid_ggd.0.grid_subset.0.identifier.index"] == 5
    assert min(space["objects_per_dimension.2.object.0.nodes"]) >= 1   # one-based

    back = read_wall_description_ggd(ods, 0)
    assert np.allclose(back.vertices_m, mesh.vertices_m)
    assert np.array_equal(back.triangles, mesh.triangles)
    assert back.component_names == mesh.component_names
    assert np.array_equal(back.component_index, mesh.component_index)
    assert back.provenance["tool"] == "test"


def test_vtk_polydata_lists_points_cells_and_components(tmp_path):
    mesh = _cylinder(0.8, -0.5, 0.5, 8, "vessel/wall")
    text = write_vtk_polydata(mesh, tmp_path / "wall.vtk").read_text()
    assert "POINTS 16 double" in text
    assert f"POLYGONS {mesh.n_triangles} {4 * mesh.n_triangles}" in text
    assert "vessel/wall" in text
