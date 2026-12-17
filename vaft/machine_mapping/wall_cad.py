"""VEST hardware as a triangulated surface mesh, read from the CAD-derived mesh file.

The mesh is built outside VAFT from the VEST Inventor model by the scripts in
``vaft/validation/studies/vest_cad_mesh_1100`` (cadmpeg for the parts and the
assembly placements, OpenCASCADE for the tessellation) and kept with the CAD,
not in the package: the CAD's redistribution is not cleared.  This module only
reads that file into a :class:`vaft.process.machine_mesh.SurfaceMesh`, whose
``provenance`` carries the source hashes, tolerances and frame transform.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from vaft.process.machine_mesh import SurfaceMesh

#: Environment variable naming the mesh file when no path is passed.
VEST_CAD_MESH_ENV = "VAFT_VEST_CAD_MESH"


def load_vest_cad_mesh(path: str | Path | None = None, *, variant: str = "physical") -> SurfaceMesh:
    """Read a VEST CAD-derived surface mesh (``.npz``) into a SurfaceMesh.

    ``path`` defaults to the file named by the ``VAFT_VEST_CAD_MESH`` environment
    variable.  The file holds ``vertices_m`` (machine frame, metres), ``triangles``,
    ``component_index``, and JSON-encoded ``component_names`` and ``provenance``.
    Component names are the assembly path of each part occurrence, for example
    ``"MIDDLE CHAMBER ASSY/MIDDLE RECTANGLE FLANGE ASSY#2/MIDDLE RECTANGLE FLANGE TUBE#1"``.
    """
    if path is None:
        path = os.environ.get(VEST_CAD_MESH_ENV)
        if not path:
            raise FileNotFoundError(
                f"No VEST CAD mesh given and {VEST_CAD_MESH_ENV} is not set. The mesh is built from the "
                "VEST CAD by vaft/validation/studies/vest_cad_mesh_1100/build_mesh.py and is not packaged."
            )
    with np.load(Path(path), allow_pickle=False) as data:
        provenance = json.loads(str(data["provenance"]))
        provenance.setdefault("file", str(Path(path).name))
        return SurfaceMesh(
            data["vertices_m"], data["triangles"], data["component_index"],
            tuple(json.loads(str(data["component_names"]))), variant, provenance,
        )


__all__ = ["VEST_CAD_MESH_ENV", "load_vest_cad_mesh"]
