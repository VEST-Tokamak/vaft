"""Check a VEST CAD-derived mesh against the existing VAFT geometry and a camera frame.

Runs in VAFT's environment::

    python -m vaft.validation.studies.vest_cad_mesh_1100.validate_mesh \\
        --mesh middle_chamber.npz --wallgeo vest_wallgeo.mat --frame 39915_306.8_ms.bmp --shot 39915 --out OUT/

1. Poloidal sections of the middle-chamber shell between ports, against the
   ``vest_wallgeo`` outboard wall tiles.
2. The rectangular port tubes: toroidal angle, height and bore, against
   ``vaft.machine_mapping.camera_visible``.
3. The mesh projected through the packaged camera pose onto a frame.
4. ``wall.description_ggd`` round trip of the port tubes, and a VTK file of the
   whole mesh for ParaView.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _bore_half_extent(mesh, axis: np.ndarray, centre: np.ndarray) -> float:
    """Distance from the port centreline to the bore wall facing ``axis``.

    The bore wall is made of triangles whose outward normal (the mesh is
    oriented) is parallel to ``axis`` and points back toward the centreline;
    the tube's outside wall has the same direction but points away from it.
    """
    v = mesh.vertices_m[mesh.triangles]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    along = normal @ axis
    offset = (v.mean(axis=1) - centre) @ axis
    inward = (np.abs(along) > 0.99) & (np.sign(along) == -np.sign(offset))
    return float(np.median(np.abs(offset[inward])))


def _save_camera_overlay(mesh, image: np.ndarray, projection, shot: int, out: Path) -> Path:
    """Project selected CAD components into the camera frame and save the study PNG."""
    from vaft.plot.models import GeometryLayer, Image2D
    from vaft.plot.renderers.images import _save_cad_mesh_overlay

    height, width = image.shape
    colours = {
        "MIDDLE SHIELD": "cyan", "RECTANGLE FLANGE": "yellow",
        "CF10": "lime", "CF12": "magenta", "RIB": "orange",
    }
    layers = []
    for key, colour in colours.items():
        names = [name for name in mesh.component_names if key in name]
        if not names:
            continue
        verts = np.vstack([mesh.select(name).vertices_m for name in names])
        verts = verts[:: max(1, len(verts) // 60000)]
        uv, valid = projection.project(verts * 100.0)  # metres to centimetres
        inside = (
            valid
            & (uv[:, 0] >= 0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        )
        layers.append(GeometryLayer(
            uv[inside, 0], uv[inside, 1], kind="points", label=key, style={"color": colour},
        ))

    model = Image2D(
        image, cmap="gray", origin="upper", vmax=np.percentile(image, 99.5),
        x_label="", y_label="", overlays=tuple(layers),
        title=f"VEST CAD mesh through the shot-{shot} pose (no occlusion)",
    )
    path = out / f"cad_mesh_on_{shot}.png"
    _save_cad_mesh_overlay(model, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--wallgeo", type=Path, help="vest_wallgeo.mat (tile table R, Z, dR, dZ)")
    parser.add_argument("--frame", type=Path, help="a camera frame of --shot")
    parser.add_argument("--shot", type=int, default=39915)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from vaft.machine_mapping.camera_visible import (
        CAMERA_LANDMARK_PORTS, PORT_APERTURE_HALF_HEIGHT_M, PORT_APERTURE_HALF_WIDTH_M, PORT_VESSEL_WALL_RADIUS_M,
    )
    from vaft.machine_mapping.registry import port_phi
    from vaft.machine_mapping.wall_cad import load_vest_cad_mesh
    from vaft.process.machine_mesh import (
        read_wall_description_ggd, toroidal_section, write_vtk_polydata, write_wall_description_ggd,
    )

    mesh = load_vest_cad_mesh(args.mesh)
    report: dict = {"mesh": str(args.mesh), "triangles": mesh.n_triangles, "components": len(mesh.component_names)}

    # 1. shell sections between the ports
    shell = mesh.select(next(n for n in mesh.component_names if n.rsplit("/", 1)[-1] == "MIDDLE SHIELD#1"))
    sections = {}
    for phi_deg in (15, 75, 135, 195, 255, 315):
        lines = toroidal_section(shell, np.deg2rad(phi_deg))
        pts = np.vstack(lines) if lines else np.zeros((0, 2))
        mid = np.abs(pts[:, 1]) < 0.3
        sections[phi_deg] = {
            "inner_R_m": float(pts[mid, 0].min()) if mid.any() else None,
            "outer_R_m": float(pts[mid, 0].max()) if mid.any() else None,
            "Z_range_m": [float(pts[:, 1].min()), float(pts[:, 1].max())] if len(pts) else None,
        }
    report["shell_sections"] = sections
    if args.wallgeo:
        import scipy.io

        tiles = scipy.io.loadmat(args.wallgeo)["wall"]
        r, z = tiles[:, 0], tiles[:, 1]
        outboard = (r > 0.79) & (r < 0.82)
        report["vest_wallgeo_outboard"] = {"R_m": sorted(set(np.round(r[outboard], 4).tolist())),
                                            "Z_range_m": [float(z[outboard].min()), float(z[outboard].max())]}

    # 2. rectangular port tubes
    tubes = {}
    for name in mesh.component_names:
        if "RECTANGLE FLANGE TUBE" not in name:
            continue
        part = mesh.select(name).vertices_m
        centre = part.mean(axis=0)
        phi = np.arctan2(centre[1], centre[0])
        radial = np.array([np.cos(phi), np.sin(phi), 0.0])
        tube = mesh.select(name)
        z_mid = 0.5 * (part[:, 2].min() + part[:, 2].max())
        on_axis = np.array([0.0, 0.0, z_mid])
        tubes[name] = {
            "phi_deg": float(np.degrees(phi) % 360.0),
            "Z_centre_m": float(z_mid),
            "bore_half_width_m": _bore_half_extent(tube, np.array([-np.sin(phi), np.cos(phi), 0.0]), on_axis),
            "bore_half_height_m": _bore_half_extent(tube, np.array([0.0, 0.0, 1.0]), on_axis),
            "inner_end_R_m": float((part @ radial).min()),
        }
    report["port_tubes"] = tubes
    report["camera_visible_constants"] = {
        "landmark_ports_phi_deg": {p: float(np.degrees(port_phi(p)) % 360.0) for p in CAMERA_LANDMARK_PORTS},
        "half_width_m": PORT_APERTURE_HALF_WIDTH_M, "half_height_m": PORT_APERTURE_HALF_HEIGHT_M,
        "wall_radius_m": PORT_VESSEL_WALL_RADIUS_M,
    }

    # 3. projection through the packaged pose
    if args.frame:
        import cv2

        from vaft.omas.process_wrapper import camera_projection_for

        projection = camera_projection_for(args.shot)
        image = cv2.imread(str(args.frame), cv2.IMREAD_GRAYSCALE)
        report["overlay_png"] = str(_save_camera_overlay(mesh, image, projection, args.shot, args.out))

    # 4. GGD round trip (port tubes) and VTK of everything
    from omas import ODS

    tube_only = [n for n in mesh.component_names if "RECTANGLE FLANGE TUBE" in n]
    from vaft.process.machine_mesh import merge_meshes
    tube_mesh = merge_meshes([mesh.select(n) for n in tube_only], provenance=dict(mesh.provenance))
    ods = ODS()
    write_wall_description_ggd(ods, tube_mesh, 0)
    back = read_wall_description_ggd(ods, 0)
    report["ggd_round_trip"] = {
        "triangles": back.n_triangles,
        "vertices_equal": bool(np.allclose(back.vertices_m, tube_mesh.vertices_m)),
        "components": list(back.component_names),
    }
    report["vtk"] = str(write_vtk_polydata(mesh, args.out / "middle_chamber.vtk"))

    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
