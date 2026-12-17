"""Triangulated surface meshes of machine hardware, and their IMAS form.

A :class:`SurfaceMesh` is the analysis-ready form of engineering CAD: vertices
in metres in the machine frame, triangles, and the component each triangle
belongs to.  It is renderer-independent and carries no CAD-native data -- no
B-rep, feature tree or assembly constraint; the CAD stays the source, and a mesh
records where it came from in ``provenance``.

The machine frame is the IMAS one used throughout VAFT: right-handed Cartesian
``X = R cos(phi)``, ``Y = R sin(phi)``, ``Z`` up, with ``phi`` counter-clockwise
seen from above.

The functions here derive from a mesh what other parts of VAFT need -- a merged
or transformed mesh, the poloidal contour where a toroidal half-plane cuts it, an
IMAS ``wall.description_ggd`` entry, and a VTK file for ParaView -- without any
CAD or rendering library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class SurfaceMesh:
    """A triangulated surface in the machine frame, grouped by component.

    ``vertices_m`` is ``(N, 3)`` in metres; ``triangles`` is ``(M, 3)`` of
    zero-based vertex indices; ``component_index`` gives, for every triangle, its
    position in ``component_names``, whose entries are ``"/"``-separated paths
    such as ``"vessel/middle_shield"``.  ``variant`` names what the mesh is for
    (``"physical"``, ``"optical"``, ``"display"``, ...) and ``provenance`` records
    the source file, its hash, the tool and the tessellation tolerance.
    """

    vertices_m: np.ndarray
    triangles: np.ndarray
    component_index: np.ndarray
    component_names: tuple[str, ...]
    variant: str = "physical"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices_m, dtype=np.float64).reshape(-1, 3)
        triangles = np.asarray(self.triangles, dtype=np.int64).reshape(-1, 3)
        component = np.asarray(self.component_index, dtype=np.int64).reshape(-1)
        names = tuple(str(name) for name in self.component_names)
        if component.shape[0] != triangles.shape[0]:
            raise ValueError(f"{triangles.shape[0]} triangles but {component.shape[0]} component indices.")
        if triangles.size and (triangles.min() < 0 or triangles.max() >= vertices.shape[0]):
            raise ValueError("A triangle refers to a vertex that does not exist.")
        if component.size and (component.min() < 0 or component.max() >= len(names)):
            raise ValueError("A triangle refers to a component that is not named.")
        if not np.isfinite(vertices).all():
            raise ValueError("Vertex coordinates must be finite.")
        object.__setattr__(self, "vertices_m", vertices)
        object.__setattr__(self, "triangles", triangles)
        object.__setattr__(self, "component_index", component)
        object.__setattr__(self, "component_names", names)
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    @property
    def n_triangles(self) -> int:
        """Number of triangles."""
        return int(self.triangles.shape[0])

    def select(self, prefix: str) -> "SurfaceMesh":
        """The triangles of every component whose path is ``prefix`` or lies under it, re-indexed."""
        keep_component = np.array(
            [name == prefix or name.startswith(prefix.rstrip("/") + "/") for name in self.component_names],
            dtype=bool,
        )
        keep = keep_component[self.component_index] if self.component_index.size else np.zeros(0, bool)
        triangles = self.triangles[keep]
        used = np.unique(triangles)
        remap = np.full(self.vertices_m.shape[0], -1, dtype=np.int64)
        remap[used] = np.arange(used.size)
        kept_components = np.flatnonzero(keep_component)
        component_remap = np.full(len(self.component_names), -1, dtype=np.int64)
        component_remap[kept_components] = np.arange(kept_components.size)
        return SurfaceMesh(
            self.vertices_m[used], remap[triangles], component_remap[self.component_index[keep]],
            tuple(self.component_names[k] for k in kept_components), self.variant, self.provenance,
        )


def merge_meshes(
    meshes: Sequence[SurfaceMesh],
    *,
    variant: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> SurfaceMesh:
    """Concatenate meshes into one, keeping each component distinct.

    Parameters
    ----------
    meshes : sequence of SurfaceMesh
        Meshes to join, in order [-].
    variant : str, optional
        Variant of the result; the first mesh's when omitted [-].
    provenance : mapping, optional
        Provenance of the result; the parts' provenance records under ``parts`` when omitted [-].

    Returns
    -------
    SurfaceMesh
        One mesh holding every vertex, triangle and component of the inputs [-].

    Convention
    ----------
    **Components are matched by name**: a component path that occurs in more than
    one input becomes one component of the result.  Vertices are not welded.

    Applicability
    -------------
    Machine-independent.
    """
    meshes = list(meshes)
    if not meshes:
        raise ValueError("Nothing to merge.")
    names: list[str] = []
    lookup: dict[str, int] = {}
    vertices, triangles, components = [], [], []
    offset = 0
    for mesh in meshes:
        mapping = np.empty(len(mesh.component_names), dtype=np.int64)
        for k, name in enumerate(mesh.component_names):
            if name not in lookup:
                lookup[name] = len(names)
                names.append(name)
            mapping[k] = lookup[name]
        vertices.append(mesh.vertices_m)
        triangles.append(mesh.triangles + offset)
        components.append(mapping[mesh.component_index])
        offset += mesh.vertices_m.shape[0]
    return SurfaceMesh(
        np.vstack(vertices), np.vstack(triangles), np.concatenate(components), tuple(names),
        variant if variant is not None else meshes[0].variant,
        provenance if provenance is not None else {"parts": [dict(mesh.provenance) for mesh in meshes]},
    )


def transform_mesh(
    mesh: SurfaceMesh,
    rotation: np.ndarray,
    translation_m: np.ndarray,
    *,
    scale: float = 1.0,
) -> SurfaceMesh:
    """Apply ``x -> rotation @ (scale * x) + translation`` to every vertex.

    Parameters
    ----------
    mesh : SurfaceMesh
        Mesh to move [-].
    rotation : array_like
        Proper rotation, ``3x3`` [-].
    translation_m : array_like
        Translation applied after the rotation [m].
    scale : float, optional
        Factor applied to the input coordinates first, e.g. ``1e-3`` for millimetres [-].

    Returns
    -------
    SurfaceMesh
        The moved mesh, same triangles and components [-].

    Raises
    ------
    ValueError
        ``rotation`` is not a proper rotation (orthonormal, determinant +1).

    Convention
    ----------
    **Only proper rotations are accepted.** A reflection would turn the mesh
    inside out and mirror hardware about a plane, which a coordinate change
    between two right-handed frames never does.

    Applicability
    -------------
    Machine-independent.
    """
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) or np.linalg.det(rotation) < 0:
        raise ValueError("rotation must be a proper rotation matrix.")
    vertices = (float(scale) * mesh.vertices_m) @ rotation.T + np.asarray(translation_m, dtype=np.float64).reshape(3)
    return SurfaceMesh(vertices, mesh.triangles, mesh.component_index, mesh.component_names,
                       mesh.variant, mesh.provenance)


def toroidal_section(
    mesh: SurfaceMesh,
    phi_rad: float,
    *,
    tolerance_m: float = 1e-7,
) -> list[np.ndarray]:
    """The poloidal contour where the half-plane at toroidal angle ``phi`` cuts the mesh.

    Parameters
    ----------
    mesh : SurfaceMesh
        Surface to cut, in the machine frame [-].
    phi_rad : float
        Toroidal angle of the half-plane, IMAS convention [rad].
    tolerance_m : float, optional
        Distance within which segment ends are joined into one polyline [m].

    Returns
    -------
    list of np.ndarray
        Polylines as ``(K, 2)`` arrays of ``(R, Z)``, closed ones repeating their
        first point at the end [m].

    Processing steps
    ----------------
    1. Every triangle whose vertices lie on both sides of the plane through the
       ``Z`` axis at ``phi`` is cut, giving one segment.
    2. Segments on the far half of the plane (``R < 0`` along ``phi``) are dropped.
    3. Segments sharing an end, within ``tolerance_m``, are chained into polylines.

    Convention
    ----------
    **A vertex exactly on the plane counts as being on its positive side**, so a
    triangle touching the plane at one vertex yields no segment and an edge lying
    in the plane is cut once.

    Defaults
    --------
    ``tolerance_m = 1e-7`` is a numerical convenience: far below any tessellation
    tolerance, far above rounding error at machine scale.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    A non-manifold or unwelded mesh, as CAD tessellation produces at part
    boundaries, gives polylines that end where two parts meet instead of one loop.
    """
    vertices = mesh.vertices_m
    normal = np.array([-np.sin(phi_rad), np.cos(phi_rad), 0.0])
    radial = np.array([np.cos(phi_rad), np.sin(phi_rad), 0.0])
    side = vertices @ normal
    positive = side >= 0.0
    tri = mesh.triangles
    pos = positive[tri]
    crossing = pos.any(axis=1) & ~pos.all(axis=1)
    segments = []
    for a, b, c in tri[crossing]:
        points = []
        for i, j in ((a, b), (b, c), (c, a)):
            if positive[i] != positive[j]:
                t = side[i] / (side[i] - side[j])
                points.append(vertices[i] + t * (vertices[j] - vertices[i]))
        if len(points) == 2:
            segments.append(points)
    if not segments:
        return []
    seg = np.array(segments)                                   # (S, 2, 3)
    r = seg @ radial
    keep = (r > 0.0).all(axis=1)
    rz = np.stack([r[keep], seg[keep][:, :, 2]], axis=-1)      # (S, 2, 2)
    return _chain_segments(rz, tolerance_m)


def _chain_segments(rz: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """Join ``(S, 2, 2)`` segments that share ends into polylines."""
    keys = np.round(rz / tolerance).astype(np.int64)
    ends: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for s in range(rz.shape[0]):
        for e in (0, 1):
            ends.setdefault((int(keys[s, e, 0]), int(keys[s, e, 1])), []).append((s, e))
    used = np.zeros(rz.shape[0], dtype=bool)
    lines = []
    for start in range(rz.shape[0]):
        if used[start]:
            continue
        used[start] = True
        path = [rz[start, 0], rz[start, 1]]
        for direction in (1, 0):            # extend forward from the end, then backward from the start
            s, e = start, direction
            while True:
                key = (int(keys[s, e, 0]), int(keys[s, e, 1]))
                nxt = next(((t, f) for t, f in ends.get(key, []) if not used[t]), None)
                if nxt is None:
                    break
                t, f = nxt
                used[t] = True
                other = rz[t, 1 - f]
                if direction == 1:
                    path.append(other)
                else:
                    path.insert(0, other)
                s, e = t, 1 - f
        lines.append(np.array(path))
    return lines


def write_wall_description_ggd(ods: Any, mesh: SurfaceMesh, description_index: int = 0) -> None:
    """Write a surface mesh into ``wall.description_ggd[description_index]``.

    Parameters
    ----------
    ods : ODS
        IMAS data structure to write into [-].
    mesh : SurfaceMesh
        Mesh in the machine frame [-].
    description_index : int, optional
        Which ``description_ggd`` entry to fill [-].

    Returns
    -------
    None
        ``ods`` is modified in place [-].

    Convention
    ----------
    **One grid, one space, Cartesian ``(x, y, z)`` in metres** (coordinate
    identifiers 1, 2, 3).  Nodes are the 0-D objects, triangles the 2-D objects,
    each listing its three nodes by **one-based** index as GGD requires.  Grid
    subset 1 is ``cells`` (identifier 5), all triangles, declared implicitly;
    every component gets its own subset listing its triangles, named by the
    component path with identifier index 0 (the data dictionary has no index for
    a hardware part), and a ``component`` entry pointing at that subset.
    ``type.name`` is the mesh variant.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    Material and thickness are not written: a CAD surface carries neither.  Writing
    is one structure element per node and per triangle, so a mesh of several
    hundred thousand triangles takes minutes; decimate a display mesh first.

    Provenance
    ----------
    .. [1] IMAS Data Dictionary 3.41, ``wall.description_ggd`` and the
       ``coordinate_identifier``, ``ggd_space_identifier`` and
       ``ggd_subset_identifier`` tables.
    """
    import json

    base = f"wall.description_ggd.{int(description_index)}"
    ods[f"{base}.type.name"] = mesh.variant
    ods[f"{base}.type.index"] = 0
    ods[f"{base}.type.description"] = json.dumps(dict(mesh.provenance), default=str, sort_keys=True)
    grid = f"{base}.grid_ggd.0"
    ods[f"{grid}.identifier.name"] = "unspecified"
    ods[f"{grid}.identifier.index"] = 0
    ods[f"{grid}.identifier.description"] = "Triangulated 3-D surface in the machine frame"
    space = f"{grid}.space.0"
    ods[f"{space}.identifier.name"] = "primary_standard"
    ods[f"{space}.identifier.index"] = 1
    ods[f"{space}.geometry_type.name"] = "standard"
    ods[f"{space}.geometry_type.index"] = 0
    ods[f"{space}.coordinates_type"] = np.array([1, 2, 3])
    nodes = f"{space}.objects_per_dimension.0.object"
    for k, point in enumerate(mesh.vertices_m):
        ods[f"{nodes}.{k}.geometry"] = point
    # Edges are not listed: triangles name their nodes directly.  The 1-D level
    # still exists, empty, because the levels are indexed by dimension.
    ods[f"{space}.objects_per_dimension.1.geometry_content.name"] = "unspecified"
    ods[f"{space}.objects_per_dimension.1.geometry_content.index"] = 0
    faces = f"{space}.objects_per_dimension.2.object"
    for k, triangle in enumerate(mesh.triangles):
        ods[f"{faces}.{k}.nodes"] = triangle + 1
    ods[f"{grid}.grid_subset.0.identifier.name"] = "cells"
    ods[f"{grid}.grid_subset.0.identifier.index"] = 5
    ods[f"{grid}.grid_subset.0.dimension"] = 3
    for c, name in enumerate(mesh.component_names):
        subset = f"{grid}.grid_subset.{c + 1}"
        ods[f"{subset}.identifier.name"] = name
        ods[f"{subset}.identifier.index"] = 0
        ods[f"{subset}.identifier.description"] = "hardware component"
        ods[f"{subset}.dimension"] = 3
        for e, face in enumerate(np.flatnonzero(mesh.component_index == c)):
            element = f"{subset}.element.{e}.object.0"
            ods[f"{element}.space"] = 1
            ods[f"{element}.dimension"] = 3
            ods[f"{element}.index"] = int(face) + 1
        ods[f"{base}.component.{c}.identifiers"] = [name]
        ods[f"{base}.component.{c}.type.0.grid_index"] = 1
        ods[f"{base}.component.{c}.type.0.grid_subset_index"] = c + 2


def read_wall_description_ggd(ods: Any, description_index: int = 0) -> SurfaceMesh:
    """Read a surface mesh written by :func:`write_wall_description_ggd` back from ``ods``.

    Parameters
    ----------
    ods : ODS
        IMAS data structure holding ``wall.description_ggd`` [-].
    description_index : int, optional
        Which ``description_ggd`` entry to read [-].

    Returns
    -------
    SurfaceMesh
        Vertices, triangles and components of that entry [-].

    Raises
    ------
    ValueError
        The grid is not a single Cartesian ``(x, y, z)`` space of triangles.

    Convention
    ----------
    **The inverse of** :func:`write_wall_description_ggd`: the space must use
    coordinate identifiers ``(1, 2, 3)``, 2-D objects must have three nodes, and a
    triangle in no named component subset is assigned to ``"unassigned"``.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] IMAS Data Dictionary 3.41, ``wall.description_ggd``; the layout is the
       one :func:`write_wall_description_ggd` documents.
    """
    import json

    base = f"wall.description_ggd.{int(description_index)}"
    space = f"{base}.grid_ggd.0.space.0"
    if list(np.asarray(ods[f"{space}.coordinates_type"]).astype(int)) != [1, 2, 3]:
        raise ValueError("Only a Cartesian (x, y, z) GGD space is supported.")
    nodes = ods[f"{space}.objects_per_dimension.0.object"]
    vertices = np.array([np.asarray(nodes[k]["geometry"], dtype=float) for k in range(len(nodes))])
    faces = ods[f"{space}.objects_per_dimension.2.object"]
    triangles = np.array([np.asarray(faces[k]["nodes"], dtype=np.int64) for k in range(len(faces))]) - 1
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Only triangle 2-D objects are supported.")
    component = np.full(triangles.shape[0], -1, dtype=np.int64)
    names: list[str] = []
    subsets = ods[f"{base}.grid_ggd.0.grid_subset"]
    if f"{base}.component" in ods:
        entries = ods[f"{base}.component"]
        for c in range(len(entries)):
            subset = subsets[int(entries[c]["type"][0]["grid_subset_index"]) - 1]
            names.append(str(list(entries[c]["identifiers"])[0]))
            elements = subset["element"] if "element" in subset else []
            for e in range(len(elements)):
                component[int(elements[e]["object"][0]["index"]) - 1] = len(names) - 1
    if (component < 0).any():
        names.append("unassigned")
        component[component < 0] = len(names) - 1
    description = ods[f"{base}.type.description"] if f"{base}.type.description" in ods else "{}"
    try:
        provenance = json.loads(description)
    except ValueError:
        provenance = {"description": description}
    variant = ods[f"{base}.type.name"] if f"{base}.type.name" in ods else "physical"
    return SurfaceMesh(vertices, triangles, component, tuple(names), str(variant), provenance)


def write_vtk_polydata(mesh: SurfaceMesh, path: str | Path) -> Path:
    """Write a mesh as a legacy-format VTK polydata file that ParaView opens.

    Parameters
    ----------
    mesh : SurfaceMesh
        Mesh to write [-].
    path : str or Path
        Output file, conventionally ``*.vtk`` [-].

    Returns
    -------
    Path
        The file written [-].

    Convention
    ----------
    **Coordinates in metres, in the machine frame**, and a per-triangle integer
    cell array ``component`` indexing ``mesh.component_names``, which a field
    named ``component_names`` lists in order.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] The VTK legacy file format (ASCII ``POLYDATA``), as ParaView reads it
       without any Python package.
    """
    path = Path(path)
    with path.open("w", encoding="ascii") as handle:
        handle.write("# vtk DataFile Version 3.0\n")
        handle.write(f"VAFT SurfaceMesh variant={mesh.variant}\nASCII\nDATASET POLYDATA\n")
        handle.write(f"POINTS {mesh.vertices_m.shape[0]} double\n")
        np.savetxt(handle, mesh.vertices_m, fmt="%.9g")
        handle.write(f"POLYGONS {mesh.n_triangles} {4 * mesh.n_triangles}\n")
        np.savetxt(handle, np.column_stack([np.full(mesh.n_triangles, 3), mesh.triangles]), fmt="%d")
        handle.write(f"CELL_DATA {mesh.n_triangles}\nSCALARS component int 1\nLOOKUP_TABLE default\n")
        np.savetxt(handle, mesh.component_index, fmt="%d")
        handle.write("FIELD component_names 1\n")
        handle.write(f"component_names 1 {len(mesh.component_names)} string\n")
        for name in mesh.component_names:
            handle.write(name.replace(" ", "_") + "\n")
    return path


__all__ = [
    "SurfaceMesh",
    "merge_meshes",
    "read_wall_description_ggd",
    "toroidal_section",
    "transform_mesh",
    "write_vtk_polydata",
    "write_wall_description_ggd",
]
