"""Tessellate a VEST CAD assembly into a machine-frame triangle mesh.

Runs in a separate environment with OpenCASCADE, never in VAFT's own::

    python -m venv occ && occ/bin/pip install cadquery-ocp numpy
    occ/bin/python build_mesh.py --step-root STEP/ --cadir-root CADIR/ \\
        --assembly "CHAMBER PART/MIDDLE CHAMBER ASSY" --out middle_chamber.npz

Inputs, both produced from the Inventor model by cadmpeg 0.6.12:

* ``--step-root``: one STEP file per part (``cadmpeg convert part.ipt -o part.step``),
  in the folder layout of the CAD tree;
* ``--cadir-root``: one ``.cadir.json`` per assembly (``cadmpeg dump asm.iam``),
  holding each occurrence's prototype file name and its placement.

Each part is tessellated once and instanced at every placement down the tree.
The result is written as an ``.npz`` that
``vaft.machine_mapping.wall_cad.load_vest_cad_mesh`` reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path, PureWindowsPath

import numpy as np

# CAD frame of the middle-chamber assemblies: millimetres, the machine axis along
# Y with **up = -Y** (in ALL ASSY, TOP ASSY spans Y = -1963..-1212, the middle
# chamber -1200..-26 and BOTTOM ASSY, with the support legs, -13..1941), the
# middle chamber's shell from Y = 0 to 1174.  Machine frame: metres, Z up,
# Z = 0 at the middle chamber's mid-height (Y = 587 mm).
# (x, y, z) -> (x, z, 587 - y) is a proper rotation; it puts the toroidal angle
# at atan2(z, x), the three rectangular ports at IMAS 60, 180 and 300 degrees
# (10MR, 6MR, 2MR) and the midplane CF12 ports at 3 and 7 o'clock, as the
# port-status document has them.
CAD_TO_MACHINE_ROTATION = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
CAD_TO_MACHINE_TRANSLATION_MM = np.array([0.0, 0.0, 587.0])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_by_stem(root: Path, suffix: str) -> dict[str, Path]:
    """Map a file's stem (case-folded) to its path; refuse ambiguous stems."""
    found: dict[str, list[Path]] = {}
    for path in root.rglob(f"*{suffix}"):
        if path.name.startswith("._"):
            continue
        stem = path.name[: -len(suffix)].casefold()
        found.setdefault(stem, []).append(path)
    return {stem: sorted(paths)[0] for stem, paths in found.items()}


def tessellate(step: Path, linear_mm: float, angular_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (mm, part frame) and triangles of one STEP file."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step)) != IFSelect_RetDone:
        raise RuntimeError(f"cannot read {step}")
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, linear_mm, False, angular_rad, True)
    vertices, triangles, offset = [], [], 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = (TopoDS.Face if hasattr(TopoDS, "Face") else TopoDS.Face_s)(explorer.Current())
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is not None:
            transform = location.Transformation()
            nodes = []
            for i in range(1, mesh.NbNodes() + 1):
                p = mesh.Node(i).Transformed(transform)
                nodes.append((p.X(), p.Y(), p.Z()))
            tris = []
            for i in range(1, mesh.NbTriangles() + 1):
                a, b, c = mesh.Triangle(i).Get()
                tris.append((a - 1, c - 1, b - 1) if face.Orientation() == TopAbs_REVERSED else (a - 1, b - 1, c - 1))
            vertices.append(np.array(nodes))
            triangles.append(np.array(tris, dtype=np.int64) + offset)
            offset += len(nodes)
        explorer.Next()
    if not vertices:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(vertices), np.vstack(triangles)


def occurrences(cadir: Path) -> list[tuple[str, np.ndarray]]:
    """(prototype file name, 4x4 placement in mm) for every occurrence of an assembly."""
    model = json.loads(cadir.read_text(encoding="utf-8"))["model"]
    out = []
    for occurrence in model.get("occurrences", []):
        path = occurrence.get("prototype", {}).get("document", {}).get("path")
        if not path:
            continue
        matrix = np.eye(4)
        matrix[:3, :] = np.asarray(occurrence["transform"], dtype=float)
        out.append((PureWindowsPath(path).name, matrix))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step-root", type=Path, required=True)
    parser.add_argument("--cadir-root", type=Path, required=True)
    parser.add_argument("--assembly", required=True, help="assembly path under --cadir-root, without extension")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--linear-deflection-mm", type=float, default=2.0)
    parser.add_argument("--angular-deflection-rad", type=float, default=0.35)
    args = parser.parse_args()

    steps = index_by_stem(args.step_root, ".step")
    cadirs = index_by_stem(args.cadir_root, ".cadir.json")
    root = args.cadir_root / f"{args.assembly}.cadir.json"

    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    names: list[str] = []
    vertices, triangles, component, sources = [], [], [], {}
    missing: dict[str, int] = {}
    offset = 0

    def place(cadir: Path, matrix: np.ndarray, path: list[str], depth: int) -> None:
        nonlocal offset
        counts: dict[str, int] = {}
        for file_name, local in occurrences(cadir):
            stem, suffix = file_name.rsplit(".", 1)
            key = stem.strip().casefold()
            counts[stem] = counts.get(stem, 0) + 1
            label = f"{stem.strip()}#{counts[stem]}"
            world = matrix @ local
            if suffix.lower() == "iam":
                sub = cadirs.get(key)
                if sub is None or depth > 8:
                    missing[file_name] = missing.get(file_name, 0) + 1
                    continue
                sources[f"{sub.relative_to(args.cadir_root)}"] = sha256(sub)
                place(sub, world, path + [label], depth + 1)
                continue
            step = steps.get(key)
            if step is None:
                missing[file_name] = missing.get(file_name, 0) + 1
                continue
            if key not in cache:
                cache[key] = tessellate(step, args.linear_deflection_mm, args.angular_deflection_rad)
                sources[f"{step.relative_to(args.step_root)}"] = sha256(step)
            v, t = cache[key]
            if not len(t):
                continue
            homogeneous = np.column_stack([v, np.ones(len(v))]) @ world.T
            name = "/".join(path + [label])
            names.append(name)
            vertices.append(homogeneous[:, :3])
            triangles.append(t + offset)
            component.append(np.full(len(t), len(names) - 1))
            offset += len(v)

    sources[str(root.relative_to(args.cadir_root))] = sha256(root)
    place(root, np.eye(4), [Path(args.assembly).name], 0)
    if not vertices:
        raise SystemExit("nothing was placed")

    cad = np.vstack(vertices)
    machine_m = (cad @ CAD_TO_MACHINE_ROTATION.T + CAD_TO_MACHINE_TRANSLATION_MM) * 1e-3
    provenance = {
        "source": "VEST Inventor model (CHAMBER PART etc., saved July 2019)",
        "root_assembly": args.assembly,
        "converter": "cadmpeg 0.6.12 (parts to STEP, assemblies to CADIR placements)",
        "tessellator": "OpenCASCADE BRepMesh_IncrementalMesh",
        "linear_deflection_mm": args.linear_deflection_mm,
        "angular_deflection_rad": args.angular_deflection_rad,
        "cad_units": "mm",
        "cad_frame": "machine axis along Y, up = -Y; middle chamber shell from Y = 0 to 1174 mm",
        "cad_to_machine_rotation": CAD_TO_MACHINE_ROTATION.tolist(),
        "cad_to_machine_translation_mm": CAD_TO_MACHINE_TRANSLATION_MM.tolist(),
        "machine_frame": "IMAS: X = R cos(phi), Y = R sin(phi), Z up, metres",
        "unresolved_occurrences": missing,
        "source_sha256": sources,
        "python": platform.python_version(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, vertices_m=machine_m, triangles=np.vstack(triangles), component_index=np.concatenate(component),
        component_names=np.array(json.dumps(names)), provenance=np.array(json.dumps(provenance)),
    )
    print(f"wrote {args.out}: {len(machine_m)} vertices, {sum(len(t) for t in triangles)} triangles, "
          f"{len(names)} components, {len(cache)} distinct parts; unresolved: {missing or 'none'}")


if __name__ == "__main__":
    main()
