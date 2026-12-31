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


def _part_mesh():
    surface = _cylinder(0.8, -0.5, 0.5, 3, "wall")
    return SurfaceMesh(surface.vertices_m, surface.triangles, np.arange(6), tuple(f"part/{i}" for i in range(6)))


def _legacy_grid(mesh=None):
    """Pre-DD-fix VAFT output, independent of the current writer."""
    from omas import ODS

    if mesh is None:
        mesh = _part_mesh()
    ods = ODS()
    ods["wall.description_ggd.0.type.name"] = "physical"
    description = ods["wall.description_ggd.0"]
    description["type.index"] = 0
    description["type.description"] = "{}"
    description["grid_ggd.0.identifier.name"] = "unspecified"
    grid = description["grid_ggd.0"]
    grid["identifier.index"] = 0
    grid["identifier.description"] = "Triangulated 3-D surface in the machine frame"
    grid["space.0.identifier.name"] = "primary_standard"
    grid["space.0.identifier.index"] = 1
    grid["space.0.geometry_type.name"] = "standard"
    grid["space.0.geometry_type.index"] = 0
    grid["space.0.coordinates_type"] = np.array([1, 2, 3])
    levels = "space.0.objects_per_dimension"
    for i, point in enumerate(mesh.vertices_m):
        grid[f"{levels}.0.object.{i}.geometry"] = point
    grid[f"{levels}.1.geometry_content.name"] = "unspecified"
    grid[f"{levels}.1.geometry_content.index"] = 0
    for i, triangle in enumerate(mesh.triangles):
        grid[f"{levels}.2.object.{i}.nodes"] = triangle + 1
    grid["grid_subset.0.identifier.name"] = "cells"
    grid["grid_subset.0.identifier.index"] = 5
    grid["grid_subset.0.dimension"] = 3
    for c, name in enumerate(mesh.component_names):
        subset = f"grid_subset.{c + 1}"
        grid[f"{subset}.identifier.name"] = name
        grid[f"{subset}.identifier.index"] = 0
        grid[f"{subset}.identifier.description"] = "hardware component"
        grid[f"{subset}.dimension"] = 3
        for e, face in enumerate(np.flatnonzero(mesh.component_index == c)):
            grid[f"{subset}.element.{e}.object.0.space"] = 1
            grid[f"{subset}.element.{e}.object.0.dimension"] = 3
            grid[f"{subset}.element.{e}.object.0.index"] = int(face) + 1
        description[f"component.{c}.identifiers"] = [name]
        description[f"component.{c}.type.0.grid_index"] = 1
        description[f"component.{c}.type.0.grid_subset_index"] = c + 2
    return ods


def test_write_groups_parts_in_one_slice_with_private_subset_ids():
    from omas import ODS

    ods = ODS()
    mesh = _part_mesh()
    write_wall_description_ggd(ods, mesh)
    description = ods["wall.description_ggd.0"]
    assert len(description["component"]) == 1
    entry = description["component.0"]
    assert "time" not in entry and "grid_ggd.0.time" not in description
    assert tuple(entry["identifiers"]) == mesh.component_names
    assert len(entry["type"]) == 6
    subsets = description["grid_ggd.0.grid_subset"]
    assert [subsets[i]["identifier.index"] for i in range(len(subsets))] == [5, -1, -2, -3, -4, -5, -6]
    for c, name in enumerate(mesh.component_names):
        subset = subsets[c + 1]
        assert subset["identifier.name"] == name
        assert entry[f"type.{c}.grid_index"] == 1
        assert entry[f"type.{c}.grid_subset_index"] == subset["identifier.index"]
        assert subset["element.0.object.0.index"] == c + 1


def test_read_legacy_parts_when_position_five_is_also_cells_id():
    mesh = read_wall_description_ggd(_legacy_grid())
    assert mesh.component_names == tuple(f"part/{i}" for i in range(6))
    np.testing.assert_array_equal(mesh.component_index, np.arange(6))


@pytest.fixture
def dd_surface():
    ods = _legacy_grid()
    description = ods["wall.description_ggd.0"]
    del description["component"]
    for i, subset_id in enumerate([-12, 42, -11, 17, 8, 2], start=1):
        description[f"grid_ggd.0.grid_subset.{i}.identifier.index"] = subset_id
    description["component.0.time"] = 0.25
    description["component.0.identifiers"] = ["inner", "outer", "port", "shield"]
    for i, subset_id in enumerate([-11, -12, 2, 42]):
        description[f"component.0.type.{i}.grid_index"] = 1
        description[f"component.0.type.{i}.grid_subset_index"] = subset_id
    return ods


def test_read_one_slice_in_identifier_order_with_sparse_subset_ids(dd_surface):
    mesh = read_wall_description_ggd(dd_surface)
    assert mesh.component_names == ("inner", "outer", "port", "shield", "unassigned")
    np.testing.assert_array_equal(mesh.component_index, [1, 3, 0, 4, 4, 2])


@pytest.mark.parametrize("link", [2, -11], ids=["dangling_position", "foreign_id"])
def test_single_link_with_a_foreign_id_is_not_legacy_by_position_alone(link):
    ods = _legacy_grid(_cylinder(0.8, -0.5, 0.5, 3, "wall"))
    ods["wall.description_ggd.0.grid_ggd.0.grid_subset.1.identifier.index"] = -11
    ods["wall.description_ggd.0.component.0.type.0.grid_subset_index"] = link
    before = dict(ods.copy().flat())
    if link == 2:
        with pytest.raises(ValueError):
            read_wall_description_ggd(ods)
    else:
        assert read_wall_description_ggd(ods).component_names == ("wall",)
    with pytest.raises(ValueError):
        write_wall_description_ggd(ods, _part_mesh())
    np.testing.assert_equal(dict(ods.flat()), before)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("component.0.identifiers", ["inner"]),
        ("component.0.type.1.grid_index", 2),
        ("component.0.type.1.grid_subset_index", 3),  # valid position, missing ID
        ("component.0.type.1.grid_subset_index", -11),
        ("component.0.type.1.grid_subset_index", None),
        ("grid_ggd.1.time", 0.5),
        ("grid_ggd.0.space.1.identifier.index", 2),
        ("grid_ggd.0.grid_subset.2.identifier.index", -11),
        ("grid_ggd.0.grid_subset.1.dimension", 2),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.space", 2),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.dimension", 2),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.index", None),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.index", -1),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.index", 0),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.index", 7),
        ("grid_ggd.0.grid_subset.1.element.0.object.0.index", 3),  # already claimed
        ("grid_ggd.0.grid_subset.1.element.0.object.1.index", 4),
    ],
)
def test_read_rejects_invalid_component_links_without_mutation(dd_surface, path, value):
    description = dd_surface["wall.description_ggd.0"]
    if value is None:
        del description[path]
    else:
        description[path] = value
    before = dict(dd_surface.copy().flat())
    with pytest.raises(ValueError):
        read_wall_description_ggd(dd_surface)
    np.testing.assert_equal(dict(dd_surface.flat()), before)


def test_successful_read_leaves_ods_untouched(dd_surface):
    layouts = [
        (dd_surface, ("inner", "outer", "port", "shield", "unassigned")),
        (_legacy_grid(), tuple(f"part/{i}" for i in range(6))),
    ]
    for ods, names in layouts:
        before = dict(ods.copy().flat())
        for index in (0, -1):
            assert read_wall_description_ggd(ods, index).component_names == names
            np.testing.assert_equal(dict(ods.flat()), before)


def test_read_does_not_merge_timed_components_even_with_legacy_positions():
    ods = _legacy_grid()
    for i in range(6):
        ods[f"wall.description_ggd.0.component.{i}.time"] = float(i)
    with pytest.raises(ValueError):
        read_wall_description_ggd(ods)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("sizes", [(4,), (4, 10), (3, 4, 5)], ids=["shrink", "repartition", "grow"])
def test_wall_description_ggd_rewrite_matches_fresh_write(sizes, legacy):
    from omas import ODS

    original = merge_meshes([_cylinder(0.8, -0.5, 0.5, 8, "outer"), _cylinder(0.2, -0.6, 0.6, 6, "inner")])
    replacement = merge_meshes(
        [_cylinder(0.7 - 0.2 * i, -0.4, 0.4, n, f"part/{i}") for i, n in enumerate(sizes)],
        variant="display", provenance={"source": "replacement"},
    )
    inputs = [a for mesh in (original, replacement) for a in (mesh.vertices_m, mesh.triangles, mesh.component_index)]
    snapshots = [a.copy() for a in inputs]
    fresh = ODS()
    ods = _legacy_grid(original) if legacy else ODS()
    if not legacy:
        write_wall_description_ggd(ods, original)
    write_wall_description_ggd(ods, replacement)
    write_wall_description_ggd(fresh, replacement)

    description = ods["wall.description_ggd.0"]
    subsets = description["grid_ggd.0.grid_subset"]
    assert len(subsets) == len(sizes) + 1
    assert len(description["component"]) == 1
    assert len(description["component.0.type"]) == len(sizes)
    assert tuple(description["component.0.identifiers"]) == replacement.component_names
    # A later subset can mask stale face references during readback.
    for c in range(len(sizes)):
        elements = subsets[c + 1]["element"]
        refs = [elements[e]["object.0.index"] for e in range(len(elements))]
        assert refs == (np.flatnonzero(replacement.component_index == c) + 1).tolist()
    np.testing.assert_equal(dict(ods.flat()), dict(fresh.flat()))
    back = read_wall_description_ggd(ods)
    assert back.variant == replacement.variant == "display"
    assert back.provenance == replacement.provenance == {"source": "replacement"}
    assert back.component_names == replacement.component_names
    np.testing.assert_array_equal(back.component_index, replacement.component_index)
    for array, snapshot in zip(inputs, snapshots):
        np.testing.assert_array_equal(array, snapshot)


def test_rewrite_without_parts_omits_slice_and_can_grow_again():
    from omas import ODS

    ods = ODS()
    empty = SurfaceMesh([], [], [], ())
    write_wall_description_ggd(ods, empty)
    assert "component" not in ods["wall.description_ggd.0"]
    write_wall_description_ggd(ods, _part_mesh())
    write_wall_description_ggd(ods, empty)
    assert "component" not in ods["wall.description_ggd.0"]
    assert len(ods["wall.description_ggd.0.grid_ggd.0.grid_subset"]) == 1
    write_wall_description_ggd(ods, _part_mesh())
    np.testing.assert_array_equal(read_wall_description_ggd(ods).component_index, np.arange(6))


def test_rewrite_reorders_parts_and_keeps_times_independent():
    from omas import ODS

    ods = ODS()
    base = "wall.description_ggd.0"
    mesh = _part_mesh()
    ods[f"{base}.grid_ggd.0.time"] = 0.25
    write_wall_description_ggd(ods, mesh)
    assert f"{base}.component.0.time" not in ods
    ods[f"{base}.component.0.time"] = 0.75
    reversed_mesh = SurfaceMesh(
        mesh.vertices_m, mesh.triangles, mesh.component_index[::-1], mesh.component_names[::-1]
    )
    write_wall_description_ggd(ods, reversed_mesh)
    assert ods[f"{base}.grid_ggd.0.time"] == 0.25
    assert ods[f"{base}.component.0.time"] == 0.75
    back = read_wall_description_ggd(ods)
    assert back.component_names == reversed_mesh.component_names
    np.testing.assert_array_equal(back.component_index, reversed_mesh.component_index)
    before = dict(ods.copy().flat())
    with pytest.raises(ValueError, match="time"):
        write_wall_description_ggd(ods, SurfaceMesh([], [], [], ()))
    np.testing.assert_equal(dict(ods.flat()), before)


@pytest.mark.parametrize(
    ("legacy", "path", "value"),
    [
        (True, "component.0.time", 0.5),
        (True, "grid_ggd.0.grid_subset.1.identifier.index", -11),
        (True, "component.1.type.0.grid_subset_index", 2),
        (False, "component.0.type.0.grid_subset_index", 2),
        (False, "component.0.type.1.grid_subset_index", -1),
        (False, "component.0.identifiers", ["part/0"]),
        (False, "grid_ggd.0.grid_subset.2.identifier.index", -1),
        (False, "grid_ggd.0.grid_subset.1.element.0.object.0.index", 7),
        (False, "grid_ggd.0.grid_subset.1.element.0.object.0.index", 2),
        *(
            (legacy, f"grid_ggd.0.space.0.{path}", value)
            for legacy in (True, False)
            for path, value in (
                ("identifier.name", "secondary"),
                ("identifier.index", 2),
                ("geometry_type.name", "fourier"),
                ("geometry_type.index", 1),
                ("objects_per_dimension.1.geometry_content.name", "edge_areas"),
                ("objects_per_dimension.1.geometry_content.index", 1),
            )
        ),
    ],
)
def test_rewrite_refuses_modified_links_without_mutation(legacy, path, value):
    from omas import ODS

    ods = _legacy_grid() if legacy else ODS()
    if not legacy:
        write_wall_description_ggd(ods, _part_mesh())
    ods[f"wall.description_ggd.0.{path}"] = value
    before = dict(ods.copy().flat())
    with pytest.raises(ValueError):
        write_wall_description_ggd(ods, _cylinder(0.7, -0.4, 0.4, 4, "new"))
    np.testing.assert_equal(dict(ods.flat()), before)


@pytest.mark.parametrize("index", [1, -2])
def test_wall_description_ggd_rewrite_preserves_siblings_and_metadata(index):
    from omas import ODS

    ods = ODS()
    ods["wall.ids_properties.comment"] = "caller"
    for i in range(3):
        ods[f"wall.description_ggd.{i}.grid_ggd.0.time"] = 0.25 * i
        write_wall_description_ggd(ods, _cylinder(0.8, -0.5, 0.5, 6, f"wall/{i}"), i)
    descriptions = ods["wall.description_ggd"]
    siblings = {i: dict(descriptions[i].copy().flat()) for i in (0, 2)}
    write_wall_description_ggd(ods, _cylinder(0.2, -0.6, 0.6, 4, "new"), index)

    assert len(ods["wall.description_ggd"]) == 3
    for i, expected in siblings.items():
        np.testing.assert_equal(dict(ods[f"wall.description_ggd.{i}"].flat()), expected)
    assert ods["wall.ids_properties.comment"] == "caller"
    assert ods["wall.description_ggd.1.grid_ggd.0.time"] == 0.25
    assert read_wall_description_ggd(ods, 1).component_names == ("new",)


@pytest.mark.parametrize("extra", ["foreign", "extra_subset", "face_measure", "invalid_provenance"])
def test_wall_description_ggd_failed_rewrite_leaves_ods_untouched(extra):
    from omas import ODS

    ods = ODS()
    mesh = _cylinder(0.8, -0.5, 0.5, 6, "wall")
    if extra == "foreign":
        ods["wall.description_ggd.0.grid_ggd.0.identifier.name"] = "other grid"
    else:
        write_wall_description_ggd(ods, mesh)
    provenance = {}
    if extra == "extra_subset":
        ods["wall.description_ggd.0.grid_ggd.0.grid_subset.2.identifier.name"] = "other subset"
    if extra == "face_measure":
        ods["wall.description_ggd.0.grid_ggd.0.space.0.objects_per_dimension.2.object.0.measure"] = 0.3
    if extra == "invalid_provenance":
        provenance["cycle"] = provenance
    before = dict(ods.copy().flat())
    replacement = merge_meshes([mesh], variant="display", provenance=provenance)
    with pytest.raises(ValueError):
        write_wall_description_ggd(ods, replacement)
    np.testing.assert_equal(dict(ods.flat()), before)


@pytest.mark.parametrize(
    "attached",
    [
        {"grid_ggd.0.space.0.objects_per_dimension.1.object.0.nodes": np.array([27, 28])},
        {"grid_ggd.0.grid_subset.0.element.0.object.0.index": 28},
        {"material.0.grid_subset.0.grid_index": 1, "material.0.grid_subset.0.grid_subset_index": 3},
    ],
    ids=["edge_object", "cells_element", "material"],
)
def test_wall_description_ggd_rewrite_refuses_attached_data(attached):
    from omas import ODS

    ods = ODS()
    original = merge_meshes([_cylinder(0.8, -0.5, 0.5, 8, "outer"), _cylinder(0.2, -0.6, 0.6, 6, "inner")])
    write_wall_description_ggd(ods, original)
    for path, value in attached.items():
        ods[f"wall.description_ggd.0.{path}"] = value
    before = dict(ods.copy().flat())
    with pytest.raises(ValueError):
        write_wall_description_ggd(ods, _cylinder(0.7, -0.4, 0.4, 4, "part/0"))
    np.testing.assert_equal(dict(ods.flat()), before)
    back = read_wall_description_ggd(ods)
    assert back.component_names == original.component_names
    np.testing.assert_array_equal(back.triangles, original.triangles)


@pytest.mark.parametrize("time", [None, 0.5], ids=["type_only", "type_and_time"])
def test_wall_description_ggd_first_write_over_prefilled_type(time):
    from omas import ODS

    ods = ODS()
    base = "wall.description_ggd.0"
    ods[f"{base}.type.name"] = "caller"
    ods[f"{base}.type.index"] = 7
    ods[f"{base}.type.description"] = "placeholder"
    if time is not None:
        ods[f"{base}.grid_ggd.0.time"] = time
    mesh = _cylinder(0.8, -0.5, 0.5, 6, "wall")
    write_wall_description_ggd(ods, mesh)
    back = read_wall_description_ggd(ods)
    assert back.variant == mesh.variant
    assert back.component_names == mesh.component_names
    assert ods[f"{base}.type.index"] == 0
    if time is not None:
        assert ods[f"{base}.grid_ggd.0.time"] == time


def test_wall_description_ggd_refuses_explicit_mesh_with_grid_path():
    from omas import ODS

    ods = ODS()
    write_wall_description_ggd(ods, _cylinder(0.8, -0.5, 0.5, 6, "wall"))
    ods["wall.description_ggd.0.grid_ggd.0.path"] = "#wall/description_ggd(2)/grid_ggd(1)"
    before = dict(ods.copy().flat())
    with pytest.raises(ValueError, match="path"):
        write_wall_description_ggd(ods, _cylinder(0.7, -0.4, 0.4, 4, "part/0"))
    np.testing.assert_equal(dict(ods.flat()), before)


def test_wall_description_ggd_failed_preparation_adds_no_slot():
    from omas import ODS

    ods = ODS()
    write_wall_description_ggd(ods, _cylinder(0.8, -0.5, 0.5, 6, "wall"))
    provenance = {}
    provenance["cycle"] = provenance
    mesh = merge_meshes([_cylinder(0.7, -0.4, 0.4, 4, "part/0")], provenance=provenance)
    with pytest.raises(ValueError):
        write_wall_description_ggd(ods, mesh, 1)
    assert "wall.description_ggd.1" not in ods
    assert len(ods["wall.description_ggd"]) == 1


def test_vtk_polydata_lists_points_cells_and_components(tmp_path):
    mesh = _cylinder(0.8, -0.5, 0.5, 8, "vessel/wall")
    text = write_vtk_polydata(mesh, tmp_path / "wall.vtk").read_text()
    assert "POINTS 16 double" in text
    assert f"POLYGONS {mesh.n_triangles} {4 * mesh.n_triangles}" in text
    assert "vessel/wall" in text
