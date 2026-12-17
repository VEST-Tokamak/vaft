# VEST CAD → analysis mesh

Turns the VEST Inventor model into a `vaft.process.machine_mesh.SurfaceMesh`
(vertices in the IMAS machine frame, triangles, components, provenance), the
canonical analysis geometry of the CAD-derived machine-geometry workflow.

The CAD and everything derived from it stay **outside the repository**: the
model's redistribution is not cleared.  Nothing in this folder ships.

## Pipeline

```text
VEST Inventor model (.ipt / .iam, CHAMBER PART etc., saved July 2019)
   │  cadmpeg 0.6.12 (open source, macOS)
   ├─ parts:      cadmpeg convert part.ipt -o part.step
   └─ assemblies: cadmpeg dump asm.iam -o asm.cadir.json   (placements only)
   │
   │  build_mesh.py   (separate venv: pip install cadquery-ocp numpy)
   ▼
mesh.npz   tessellated with OpenCASCADE, instanced down the assembly tree,
           moved into the machine frame, with source hashes in provenance
   │
   │  vaft.machine_mapping.wall_cad.load_vest_cad_mesh
   ▼
SurfaceMesh ── toroidal_section ── poloidal contours
            ── write_wall_description_ggd ── IMAS wall.description_ggd
            ── write_vtk_polydata ── ParaView
```

`validate_mesh.py` (VAFT environment) checks a mesh against `vest_wallgeo`,
against the camera landmarks of `vaft.machine_mapping.camera_visible`, and by
projecting it through a packaged camera pose onto a frame.

## Coverage of the 2019 model with cadmpeg 0.6.12

* Parts: 157 of 164 convert to closed, checked STEP.  The other seven are
  2010-format parts or parts cadmpeg reads without geometry
  (`CENTER PART/TF CENTER SUPPORT`, `-02`, `-03`, `TF CENTER JUMP-02`,
  `CHAMBER PART/CF10 FLANGE TANGENTIAL TUBE`, `TURBO PUMP`,
  `ASSY/CENTER ASSY_하위`); they need a STEP export from Inventor.
* Assemblies: 49 of 53 are read.  `TF ASSY`, `CHAMBER ASSY`, `CHAMBER ASSY-01`
  and `CF10 TANGENTIAL ASSY` are 2010-format; in `TOP ASSY`, `BOTTOM ASSY` and
  `CENTER ASSY` cadmpeg finds the placements but not which part each belongs to.
  The `MIDDLE` branch (middle chamber, the three rectangular ports, CF10/CF12
  ports, ribs) composes completely; the whole machine needs one assembly-level
  STEP of `ALL ASSY` from Inventor.

## Frame

The middle-chamber assemblies are in millimetres with the machine axis along
`Y` and **up = -Y**: placed in `ALL ASSY`, `TOP ASSY` spans `Y = -1963..-1212`,
the middle chamber `-1200..-26` and `BOTTOM ASSY` (which carries the support
legs) `-13..1941`.  The middle chamber's shell runs from `Y = 0` to `1174`.
`build_mesh.py` maps `(x, y, z) -> (x, z, 587 - y) / 1000`, a proper rotation,
so the toroidal angle is `atan2(z, x)`.  That puts the three rectangular ports
at IMAS 60, 180 and 300 degrees (10MR, 6MR, 2MR), and the midplane round ports
where the 2023 port-status document has them: CF12 at 3 and 7 o'clock, CF10 at
1, 4, 5, 8, 9 and 12 o'clock.  The one difference is 11 o'clock, CF10 in the
2019 model and `11M12` in the 2023 document.

## Middle chamber result (2 mm / 0.35 rad tessellation)

357 246 triangles, 111 components, 12 distinct parts, every occurrence resolved.

| check | CAD mesh | reference |
|---|---|---|
| rectangular port bore | 0.121 x 0.346 m half-extent | `camera_visible`: 0.121, 0.346 |
| port angles, centre | 300 / 60 / 180 deg, Z = 0 | 2MR / 10MR / 6MR, Z = 0 |
| shell section between ports | R 0.799-0.805 m, Z +-0.587 m (flanges to +-0.600) | `vest_wallgeo` outboard tiles R 0.792-0.816 m, Z +-0.6075 m |
| `wall.description_ggd` round trip (port tubes) | vertices and components identical | - |

## Open: is the camera image mirrored?

The two calibration landmarks, 2MR and 10MR, are mirror images about the plane
through the camera, so the pose fit cannot tell a mirrored image from a direct
one.  The CAD mesh projected through the 47518 pose lands on the visible round
ports on both sides of the centre stack in either reading; the port sizes seen
in that frame do not decide it either.  A direct view is assumed.  Open: #746
(no record of the camera optics).
