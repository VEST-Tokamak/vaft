# Shared machine geometry

`vaft.plot.machine_geometry.machine_geometry_registry(data, manifest=manifest)`
extracts immutable source records through the existing OMAS/native IMAS path
accessor. Optional `families` selects registered families. An unknown family
raises; missing geometry in a registered family produces no record.

The registry includes Thomson and CES measurement sites, Langmuir sites,
SXR and interferometer LOS, and stored non-axisymmetric conductor segments.
CES sites do not define a CES LOS. Dynamic CES coordinates are accepted as static
only when all stored samples agree. Unknown toroidal position remains unknown.
A partially populated reflection point causes the LOS to be omitted.

Each record retains cylindrical source coordinates (m, rad), a semantic kind,
IDS source path and JSON provenance. Pass the cross-shot fixture manifest to
retain its source shots, artifact checksums, source times, processing histories,
geometry reference and nonphysical-discharge flag. Without a manifest, source
shots/eras remain unknown; stored IDS comments and code parameters are retained.
If an IDS has several source artifacts, the channel identifier selects the
matching frequency when unambiguous. Otherwise the record marks its source
ambiguous and retains all candidates.

`project_machine_geometry(record, view)` returns existing `GeometryLayer` or
`Geometry3DLayer` models for `rz`, `top`, `3d` or `camera`. It returns `None` for
views requiring an unknown phi. Cartesian axes follow `X=R cos(phi)` and
`Y=R sin(phi)`. Straight LOS legs are sampled in Cartesian space before
projection; a reflected LOS retains every stored corner. Coil endpoints are
retained, with gaps between discontinuous elements. No loop closure is invented.
When phi is unknown, the R-Z view normally shows the stored vertices as
points. A reference path drawn directly in R-Z by its source, such as the
HR4000 bottom survey, can appear as a schematic line in that view.

Camera projection requires the existing calibrated `CameraProjection` instance
via `projection=`. The adapter converts metres to centimetres, calls its
`project` method and inserts NaN at invalid samples so the renderer cannot join
across those samples. Sampling resolution is a presentation control.

The representation also supports explicit trajectories and unit Cartesian
launch directions. `axis_length` only controls the displayed axis extent.
The fixture manifest adds the mapper-derived Thomson 8MM10→1MM10 chord and
five scattering sites. Those sites lie on the derived chord; the positions
remain distinct from direct density and temperature measurements. It also
carries the 39915-era provisional CAD EC origin/steering and the model-derived
NBI source/beam axis. The NBI source and aperture heights are checked against
`mdescr_VEST_190307.dat`; the axis is not an as-built hardware claim. The
fixture includes one full MID coil sector using every conductor element from
the packaged GPEC geometry. The MID reference model is labelled shot 48226;
its projection on the fixture's 39915 machine does not imply simultaneous
operation. The camera reference is a separate 39915 calibration asset pair;
no camera frame is copied. CES profile sites carry their own measurement
semantics.

The `spectrometer_uv` family includes schematic optical paths from
`vest.yaml` in the cross-shot fixture and for documented VEST study shots.
Call `vaft.machine_mapping.spectrometer_uv.resolve_filterscope_geometry(shot)`
for the reference R-Z centerlines, named or candidate ports, derived IMAS
azimuths, study assignments and per-shot adjustments. The named references
are 6MR for the midplane, 5T6 for the upper view and 3B6/9B6 for the lower CES
views. Shot #40531 also offers two estimated copies of the documented R-Z
path at the candidate ports. A 2025 ShotLog adjustment carries its original
value and a separate display estimate in the mapped IDS comment. The
estimate uses the 6MR reference plane and interprets positive tilt as +Z.
For settings without a numeric angle or height the plot shows the nominal
midplane as a reference. The original angular convention, actual rotation
axis and actual collecting head remain unresolved. The standard IDS
endpoint fields retain their existing nominal port azimuth.

The geometry additions are model/mapper records in the manifest when DD 3.41
has no appropriate source leaf. Every such record cites its source key,
processing and source hashes. NBI's `source_model_key: 0` is a configuration
key, not a physical VEST shot.

`machine_geometry_view(data, view, families=..., manifest=...)` builds existing
`GeometryLayers`/`Geometry3DLayers` models for `rz`, `top`, `3d`, and `camera`
from one registry. Camera needs `projection=camera_projection_for(39915)` or
another explicitly calibrated `CameraProjection`. The family selection is
shared by all four views; unsupported families raise and unavailable
coordinates are omitted. Missing Z still permits a top view if R and phi are
stored, while 3-D and camera require all three coordinates. An unknown phi
allows stored R-Z vertices to be shown as points without drawing a chord.
The composed public `machine_geometry_poloidal`, `machine_geometry_topview`,
and `machine_geometry3d` plots accept the same `geometry_manifest=` and
`geometry_families=` options, so the fixture's derived geometry and notice
appear alongside their machine context. They may use `geometry_data=` when
that geometry is supplied separately from the plotted machine IDS.

For an ordinary VEST shot, the registry adds the derived Thomson laser port
chord only when the IDS has a real source shot and at least two stored
scattering locations with toroidal angles matching the VEST mapper. An
unmapped or inconsistent Thomson IDS keeps only its stored coordinates. The
shot identifies the channel data used for that check; the static port-map
geometry has an unverified era and is not attributed to the discharge.
When the cross-shot fixture's equilibrium comes from a different shot than
its geometry reference, composed top and 3-D views omit that equilibrium.

The canonical `plot_camera_visible_image(..., overlay="machine_geometry",
geometry_data=fixture, geometry_manifest=manifest, geometry_families=(...))`
uses this same projection over an actual camera frame and marks the image as
cross-shot. Individual families can be named directly in `overlay`, for
example `overlay=("thomson_scattering", "coils_non_axisymmetric")`, using
the same registry. The notebook atlas instead plots the calibrated geometry against
pixel axes without loading a large camera frame. Its four panels all carry
the cross-shot notice and shot-39915 geometry reference.

## Same-shot equilibrium section over a real FAST-camera frame

`overlay="equilibrium_section"` uses one physical shot. It combines the mapped
PF active rectangles, PF passive loop outlines, limiter, EFIT flux-loop and
B-pol sensor locations, and one stored equilibrium slice. Only sensors named
by that slice's `constraints.flux_loop` and `constraints.bpol_probe` are used;
their measured and reconstructed values are not encoded by the markers.
Axisymmetric contours are placed in an explicit toroidal plane, by default
the camera port 6MR (`section_phi=π` in IMAS radians). B-pol probes retain
their own mapped phi. A flux loop with R and Z but no scalar phi is projected
as a full toroidal ring. The calibrated camera model converts the resulting
machine coordinates from metres to centimetres, and invalid vertices break
the projected line. This is a geometric overlay, not an occlusion model.

From a Git checkout, `sample_ods(39915)` and
`sample_camera_visible_frame_paths(39915)` provide a same-shot offline example:

```python
import cv2
import vaft.omas as vomas
from vaft.omas.sample import sample_ods
from vaft.data.resources import sample_camera_visible_frame_paths
from vaft.machine_mapping.camera_visible import (
    vfit_camera_visible_dynamic, vfit_camera_visible_static,
)

ods = sample_ods(39915)
frames = [(t, p) for t, p in sample_camera_visible_frame_paths(39915)
          if 0.316 <= t <= 0.326]  # the stored complete EFIT sections
images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for _, path in frames]
vfit_camera_visible_static(ods, lines_n=images[0].shape[0],
                           columns_n=images[0].shape[1], source="archived 39915 FAST frames")
vfit_camera_visible_dynamic(ods, images=images, times_s=[t for t, _ in frames])

rz_figure, rz_axes = vomas.plot_machine_geometry_poloidal(
    ods, overlay="equilibrium_section", time_slice=3)
camera_figure, camera_axes = vomas.plot_camera_visible_image(
    ods, overlay="equilibrium_section", frame_index=7)
movie = vomas.plot_camera_visible_image(ods, overlay="equilibrium_section",
                                        animation=True, fps=10)
movie.save("vest-39915-equilibrium-section.mp4")
```

The animation uses VAFT's existing MP4/WebM/GIF export and JSON sidecar. Each
frame title and sidecar pair the actual camera time with the nearest stored
equilibrium time and their difference; there is no interpolated equilibrium.
The sample's 331 ms equilibrium has no LCFS and `psi_axis=psi_boundary`, so
the complete-section interval ends at 326 ms: 26 camera frames. The movie
plays at a presentation rate of 10 fps; the physical camera times remain in
the sidecar. MP4/WebM needs `vaft[video]`. The archived camera PNGs are part
of the repository sample and are not included in the wheel.
