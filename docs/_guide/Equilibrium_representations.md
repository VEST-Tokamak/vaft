---
title: Equilibrium representations
author: VEST team
date: 2026-09-28 09:00
category: guide
layout: post
permalink: /reference/equilibrium-representations/
guide:
  architecture: One canonical EquilibriumData, and five kinds of thing derived from it (coordinate, projection, representation, derived quantity, solver convention), each with its VAFT entry points.
  prerequisites: An equilibrium record; the packaged 39915 sample is enough.
  expected: For every branch of the equilibrium hierarchy, which category it belongs to, which public API implements it, what provenance it carries, and what is still missing.
related:
  notebooks: [equilibrium-representations]
  api: [process, formula, plot, diagram, code]
---

A tokamak equilibrium reaches an analysis as $\psi(R,Z)$, a $q(\psi)$ profile, a
$\rho_{tor,N}$ grid, a set of Miller numbers, Fourier boundary coefficients, a PEST grid, camera
pixels, a field-line trajectory, an $m/n$ helical perturbation or a local transport input. These
forms are related, but they are not interchangeable. This page names the five kinds of object
VAFT derives from an equilibrium (coordinates, projections, representations, derived quantities and
solver conventions), maps each onto the functions that implement it, and lists what is not yet implemented.

Every branch starts from one canonical record, `vaft.data.EquilibriumData`, built by
`vaft.process.as_equilibrium` from an ODS, a GEQDSK or an analytic generator. The record keeps the
source's convention and does not convert it on construction. What follows is always

```text
canonical state  +  explicit transformation  =  derived object (with provenance)
```

and never one object that holds every coordinate, projection and approximation at once.

## The five categories

| Category | Answers | VAFT examples | Is not |
| --- | --- | --- | --- |
| coordinate | *where* a quantity is parameterized | $\psi_N$, $\rho_{pol,N}$, $\rho_{tor,N}$, PEST $\theta^*$ | $\rho_{tor,N} = \sqrt{\psi_N}$ |
| projection | *where* the same object is viewed | R–Z plane, top view, 3-D embedding, camera pixels | a camera overlay as a 2-D equilibrium |
| representation | *how* the state is encoded or approximated | Miller surface, `FourierSurface`, Solov'ev fit, prescribed island | Miller as an arbitrary LCFS |
| derived quantity | *what physics* follows from the state | $q$, shear, $a/L_T$, rational surfaces, shaping | $a/L_T$ as a radial coordinate |
| solver convention | *how an external code* stores it | COCOS index, Wb vs Wb/rad, DCON/GPEC Jacobian, TGLF units | a Fourier contour angle as a magnetic angle |

### Coordinate

A coordinate labels positions in the plasma. A quantity is a function *of* it, and changing the
coordinate changes the abscissa but not the physics. Radial coordinates label flux surfaces.
Poloidal coordinates label points on one surface. Two coordinates can share the range $[0,1]$ or
$[0,2\pi)$ and still label different points. The definition, not the range or the name, makes a
coordinate.

* `vaft.process.derive_radial_coordinates(eq)` returns `psi_n`, `rho_pol_n` and `rho_tor_n` as
  `DerivedValue` records. Each record gives its definition, for example
  `sqrt(int_0^psi_n q dpsi_n' / int_0^1 q dpsi_n')` for $\rho_{tor,N}$, an integral over the
  normalized flux whose ratio needs no COCOS. When the record cannot
  form $\rho_{tor,N}$, it gives a reason and does not substitute $\sqrt{\psi_N}$.
* `vaft.process.MappedPositions` from `equilibrium_mapping_thomson_scattering` and
  `equilibrium_mapping_charge_exchange` gives each kinetic channel in every radial coordinate the
  equilibrium supports ([Equilibrium and kinetic profiles]({{ '/workflows/equilibrium-kinetic-profiles/' | relative_url }})).
* `vaft.process.straight_field_line_map` returns a `StraightFieldLineMap` that evaluates the
  PEST angle $\theta^*$ and $\psi_N$ at any $(R,Z)$ and tabulates `theta` and `theta_star` on a
  surface.
* `vaft.formula.generalized_straight_field_line_angle` gives the PEST, Boozer, Hamada and
  equal-arc angles of one surface. `vaft.formula.sfl_toroidal_angle_shift` gives the matching
  toroidal shift $\nu$. The family is drawn by `vaft.diagram.sfl_coordinate_taxonomy`
  ([Scientific diagrams]({{ '/reference/diagrams/' | relative_url }}#straight-field-line-coordinates)).

**Is not:** $\rho_{tor,N}$ is not $\sqrt{\psi_N}$, and the geometric angle
$\theta = \mathrm{atan2}(Z-Z_a, R-R_a)$ is not the PEST $\theta^*$. The packaged 39915 ODS stores
$\sqrt{\psi_N}$ under `profiles_1d.rho_tor_norm`, so the stored name does not tell you the
definition (see [Gaps](#gaps)).

### Projection

A projection shows the same physical object in another space: the poloidal plane, the machine
$X$–$Y$ plane, a 3-D scene or a detector. It creates no new equilibrium, fits nothing and loses no
physics that the viewing geometry does not remove. It can add calibration: a camera projection
depends on a calibrated camera model as well as on the equilibrium.

* The R–Z flux map, drawn by the `equilibrium_field_psi` plot recipe from a `vaft.plot.Field2D`
  model.
* The top view, `vaft.plot.equilibrium_geometry_topview`.
* The camera view: `vaft.omas.camera_projection_for` returns a calibrated
  `vaft.process.camera_geometry.CameraProjection`, and `vaft.omas.compute_camera_visible_efit_overlay`
  projects the LCFS and flux surfaces into pixels without writing anything back.
* The 3-D axisymmetric embedding: `vaft.process.camera_geometry.sweep_toroidal` sweeps a contour
  toroidally, and `vaft.plot.Geometry3DLayers` / `vaft.plot.render_geometry_3d_layers` draw it.

**Is not:** a camera overlay is not a 2-D equilibrium, and a toroidal sweep of an axisymmetric
surface is not a 3-D equilibrium.

### Representation

A representation encodes the state, or part of it, in another form, usually with fewer degrees
of freedom. It is lossy, so it has to report how well it reproduces what it replaced. A
representation fitted to the state describes it only within its fit validity.

* `vaft.process.fit_miller_surface` returns a `MillerFitResult` with `rms_error`,
  `normalized_rms_error`, `max_error`, `hausdorff_distance`, `accepted` and `reason`. It refuses
  surfaces near an active X-point.
* `vaft.process.fit_fourier_surface` / `evaluate_fourier_surface` / `fit_fourier_surface_sequence`
  work with `vaft.data.FourierSurface`, which records its curve parameter in `angle_convention`
  (`"arc_length"`).
* The analytic ladder: `vaft.process.solovev_to_equilibrium` and `solovev_example(topology=...)`,
  `vaft.process.guazzotto_freidberg_to_equilibrium` for Guazzotto–Freidberg parts 1 and 2, and
  the inverse fit `vaft.process.fit_solovev`. All of them return or consume `EquilibriumData`, so
  an analytic state follows the same downstream paths as a reconstruction.
* A prescribed island: `vaft.process.MagneticIslandSpec` and `magnetic_island_topology`.

**Is not:** a Miller shape is not an arbitrary LCFS. A fit that works on the nearly up-down
symmetric VEST limited boundary says nothing about beans, racetracks or diverted shapes
(`notebooks/edge_and_boundary_representation.ipynb`).

### Derived quantity

A derived quantity is physics computed from the state: a number or profile that the equilibrium
implies, not a new label for positions. It is plotted *against* a coordinate. Its value can
depend on the coordinate and length scale used to define it, and then that choice is part of the
quantity.

* $q$, magnetic shear and $\alpha$ on a Miller surface (`MillerSurface.q`, `.magnetic_shear`,
  `.alpha`), and $q$ recomputed from the PEST map as $F\oint dl/(R|\nabla\psi|)$.
* Shaping observables from `vaft.process.contour_shaping_observables`, and the boundary topology
  record from `vaft.process.derive_boundary_representation` (`Topology`, X-points, strike points,
  gaps).
* Normalized gradients: `vaft.process.profile_gradients.profile_gradient`, which keeps the plot
  coordinate, the gradient coordinate and the reference length apart and records all three
  (see [Profile gradients](#profile-gradients) below). The older kernels
  `vaft.formula.normalized_gradient_scale_length(x, y, a)` and
  `SyntheticKineticProfiles.a_over_L(channel, coordinate)` take no equilibrium map.

**Is not:** $a/L_T$ is not a radial coordinate. On one $T_e$ profile at $\rho_{tor,N}=0.6$, the
reference notebook gets 3.0, 2.95, 2.07 and 2.95 from four gradient conventions. A gradient is
defined only once its derivative coordinate and its reference length are stated.

### Profile gradients

`vaft.process.profile_gradients` computes $-L\,d\ln f/dx_g$ with four separate roles:

| argument | role | values |
| --- | --- | --- |
| `coordinate` | the abscissa the result is placed on | any `RADIAL_COORDINATES` name |
| `gradient_coordinate` | what the derivative is taken with respect to | any `RADIAL_COORDINATES` name; `r_minor` or `r_outboard` for a normalized result |
| `reference_length` | the length that multiplies the derivative | `None`, `a_minor`, `R_major_axis`, `R_major_surface`, `L_ref` |
| `convention` | a code preset resolving the two above | `tglf`, `cgyro`, `gs2`, `gkw`, `gene` |

`radial_coordinate_map(eq, time)` gives every coordinate of the registry on one slice's
$\psi$ grid, each as a `DerivedValue`: $\psi_N$, $\rho_{pol,N}$, $\rho_{tor,N}$ (from $q$, never the
$\sqrt{\psi_N}$ proxy), the midplane crossings `r_inboard`/`r_outboard` at the axis height,
`r_center`, `r_minor` $=(R_{out}-R_{in})/2$ and `r_minor_norm` $= r_{minor}/a$. Here $a$ is
`r_minor` on the LCFS. That is not the contour half-width `minor_radius` of
`derive_global_descriptors`, and `r_minor` is never $R_{out}-R_{axis}$.
`radial_coordinate_map_from_arrays` builds the same map from stored radii, such as an
`input.gacode`.

The profile is differentiated on its own grid. The chain rule $d/dx_g = (dx_p/dx_g)\,d/dx_p$
then carries it through the map, and only then is it interpolated, which is GACODE's order.

```python
from vaft.process.profile_gradients import profile_gradient, radial_coordinate_map

cmap = radial_coordinate_map(ods, time=0.32)          # one equilibrium slice, chosen by time
psi_norm = np.linspace(0.0, 1.0, 101)
te = 200.0 * (1.0 - 0.9 * psi_norm) ** 1.5 + 10.0   # an analytic T_e [eV] on psi_norm
rho = np.linspace(0.2, 0.8, 4)
a_lt = profile_gradient(te, psi_norm, "psi_norm", equilibrium=cmap,
                        coordinate="rho_tor_norm", convention="tglf", at=rho)
r_lt = profile_gradient(te, psi_norm, "psi_norm", equilibrium=cmap, coordinate="rho_tor_norm",
                        gradient_coordinate="r_minor", reference_length="R_major_axis", at=rho)
r_lt.values / a_lt.values                      # R0/a at every point: the same physical derivative
a_lt.metadata["mathematical_definition"]     # '-a * d(log(f)) / d(r_minor)'
```

Each result carries `quantity`, `source_quantity`, `plot_coordinate`, `gradient_coordinate`,
`reference_length` (definition, symbol, value, unit, provenance), `requested_convention`, the
resolved convention and `mathematical_definition`.

**Presets**

* `tglf` and `cgyro` resolve to `r_minor` and `a_minor`, the GACODE definition. On the
  locpargen 48224 fixture, `tglf` reproduces `RLTS_*`/`RLNS_*`.
* `gs2` needs the run's `irho` and `local_eq`:
  * `irho = 2` with a numerical equilibrium resolves to `a_minor`;
  * `irho = 2` with Miller (`local_eq`) resolves to the run's own `L_ref`;
  * other `irho` values are refused.
* `gkw` needs `geom_type`:
  * `circ` resolves to `R_major_axis`;
  * `s-alpha` resolves to the run's `L_ref`;
  * shaped geometries are refused, because their $\psi$ uses the surface's global $R$
    extremes.
* `gene` takes the run's own gradient coordinate and `L_ref` and is never a fixed major radius.

Whatever cannot be formed is refused with `ValueError`, never extrapolated:

* a non-monotonic map;
* a point outside the radial support;
* a profile value that is not positive;
* an unavailable coordinate or reference length.

The `*_profile_gradient` plot views are built on this layer; see
[Normalized gradients]({{ '/workflows/equilibrium-kinetic-profiles/' | relative_url }}#normalized-gradients).

### Solver convention

A solver convention is how a code, a file format or an IMAS version stores a state: the COCOS
index, the sign and direction choices it implies, the flux unit (Wb or Wb/rad), the poloidal-angle
Jacobian of a solver mesh, and a code's normalizations. It changes numbers without changing
physics. Quantities from two sources are comparable only after their conventions are converted to
a common one.

* `vaft.data.EquilibriumConvention` (`cocos`, `psi_per_radian`, sign fields, `source`, and
  `contradicted` when the data disagree with the declaration). `vaft.process.convert_cocos(eq, target)`
  converts it explicitly. [Process reference: cocos]({{ '/reference/process/cocos/' | relative_url }}).
* `vaft.process.straight_field_line_tables` reads the angle tables of a DCON/GPEC mesh and
  requires `jacobian=` to be named. `lab_to_straight_field_line` applies them.
* `TGLFNormalisation` in `vaft.code.gacode.tglf.inputs` gives TGLF's $a$, $c_s$, $\rho_s$ and
  $B_\mathrm{unit}$ from explicit definitions, checked against `locpargen`.

**Is not:** a Fourier curve parameter is not a magnetic poloidal angle. `FourierSurface` uses an
arc-length angle, which differs from both the geometric and the PEST angle on the same surface.
Reading a solver's angle (`straight_field_line_tables`) is also different from constructing one
from the equilibrium (`straight_field_line_map`).

## The hierarchy in VAFT

`EquilibriumData` is a single-slice, axisymmetric working model for numerical
algorithms, not a persistence format. GEQDSK, ODS, and native IDS remain the
storage and interchange records. A `DerivedValue` records its SI unit,
definition, source fields, convention, method, tolerances, and quality; missing
or ambiguous inputs produce an unavailable value with a reason. VAFT does not
guess one COCOS index when observable signs admit several.

The normalized radial coordinates are
$\psi_N=(\psi-\psi_{axis})/(\psi_{boundary}-\psi_{axis})$,
$\rho_{pol,N}=\sqrt{\psi_N}$, and
$\rho_{tor,N}=\sqrt{\int q\,d\psi/\int_{boundary}q\,d\psi}$.
A non-monotonic toroidal-flux mapping is reported, rather than repaired by
taking absolute values. Shape descriptors use
`major_radius=(R_out+R_in)/2`; the LCFS area centroid is recorded separately
because it is the radius needed for Pappus's volume theorem. Poloidal-field
calculations honor the COCOS `e_Bp` factor, so `beta_p` and `li` agree across
Wb and Wb/rad representations.

Local Miller fits report RMS, maximum, and Hausdorff contour errors. Fits near
the separatrix (`psi_n >= 0.995`) or within `0.05a` of an X-point are flagged
because the local form is unreliable there. The analytic Solov'ev model assumes
axisymmetric constant-`p'` and constant-`FF'` solutions; it is an example and
regression model rather than a general experimental equilibrium solver.

Edge `dRsep` follows the DIII-D/EFIT sign: `R_out(psi_X,lower) - R_out(psi_X,upper)`
at the magnetic-axis height, in metres. It is negative for a lower single null,
zero for a balanced double null and positive for an upper single null, the
meaning of the EFIT a-file `DRSEP` and of the published magnetic-balance scans.
**Sign change (#2324/#2325):** earlier versions published upper-minus-lower, so
every stored signed value from them is reversed. Absolute jumps, such as the
free-boundary scan's `d_r_sep_jump_m`, are unaffected. How to tell old values
from new ones, and how to migrate them, is in
[dRsep sign migration](#drsep-sign-migration-2325). The formula is
`vaft.formula.separatrix_radial_separation`. Its first-order flux form and
the normalisation by `lambda_q` are `separatrix_separation_from_flux_imbalance`
and `separatrix_imbalance_to_heat_flux_width`. That ratio compares the
magnetic offset with the SOL heat channel. It does not predict how power is
shared between the divertors.

The upper and lower X-points behind it are chosen per side of the magnetic
axis. An active X-point is used if there is one. Otherwise the choice is the
saddle that lies outside the separatrix (`psi_n >= 1 - window`, never an
interior saddle), sits in the divertor sector (`|Z_X - Z_axis| >= |R_X - R_axis|`),
bounds the plasma's own flux basin, and has the smallest `psi_n`, so a
downstream null further out is not used. Two such saddles that the grid
cannot tell apart in flux leave that side ambiguous. The chosen X-points carry
`role` (`primary` or `secondary`) and `branch` on `x_points`. The radii,
fluxes, flux unit, crossings and resolution are in `d_r_sep.quality`.

The value is published as available only for a diverted topology. A limited
or ambiguous boundary with two external nulls keeps the geometric number in
`d_r_sep.value`, with `quality["applicability"] == "geometric_only"` and a
reason, so it is never mistaken for a magnetic-balance sample. A missing
secondary null, an unreached flux level or a missing magnetic axis is
unavailable, never zero, and the geometric centre is not used as a fallback
reference height.

**IMAS/OMAS mapping (DD 3.41).** The data dictionary has no leaf for a signed
upper-minus-lower separation. VAFT therefore writes only the standard topology
leaves, and re-derives the signed value from the stored flux map when it is
needed.

- `GEQDSK.to_omas` (with derived data) and
  `vaft.omas.update.update_equilibrium_boundary_topology` write:
  - `boundary.type` and `boundary_separatrix.type`: 0 limiter or 1 diverted,
    and only when the topology is determinate;
  - `boundary.x_point` and `boundary_separatrix.x_point`: the active X-points
    only;
  - `boundary_separatrix.psi`;
  - for a diverted boundary with a secondary X-point,
    `boundary_secondary_separatrix.psi`, its `x_point` and its
    `distance_inner_outer`.
- `distance_inner_outer` is the DD's own quantity: unsigned, inner to outer,
  at the height of the inner separatrix's largest R. It is not `|dRsep|`.
- Every topology leaf is cleared before it is written. Reprocessing a slice
  into a limited, ambiguous or failed state therefore leaves no stale
  secondary separatrix.
- A vacuum or terminated slice is cleared, not labelled limited.
- Fluxes are written in the ODS's convention.
  `boundary_secondary_separatrix.psi` is on the COCOS psi-scaling list.
- `update_equilibrium_boundary` stays geometry-only and cheap. The topology
  update is a separate call, because it runs the full saddle analysis.

`vaft.process.equilibrium.separatrix_balance_series(ods)` returns a
`SeparatrixBalanceSeries` for an equilibrium history. It holds, per slice:
- the signed dRsep, which is NaN unless the slice is a diverted balance sample;
- a state: `valid`, `limited`, `unavailable`, `ambiguous`, `no_plasma` or
  `failed`;
- the geometric value of limited or ambiguous slices;
- the DN/near-DN resolution;
- the native EFIT `DRSEP`, aligned to metres.

It never modifies its input. EFIT's `DRSEP` is centimetres with the same sign
(`shapesurf.F90`), but some values do not carry that sign:
- EFIT writes a 40 cm default whenever its LCFS lies within 10 cm of a wall
  region. On VEST that is nearly every slice.
- `MAR` is an unsigned magnitude.

Only `SNT`, `SNB` and `DN` values are compared. Everything else is NaN with a
reason. Newer DD 4.x boundary representations are not mapped yet.

Two plots draw these results without computing anything themselves.
`vaft.omas.plot_equilibrium_time_d_r_sep(ods_or_list)` draws the signed history
from `vaft.process.equilibrium.separatrix_balance_series`. Each discharge
keeps its own time base, and the usual `label=`, `time_range=` and
`xunit=` options apply, with `yunit="mm"` or `"m"`. A valid slice is drawn as
its signed value. A confirmed limited slice is an `x` at zero with its own
legend entry: it is a category, not a balanced double null. An unavailable,
ambiguous, failed or no-plasma slice is a gap, and no line joins across it. A
zero line is always drawn. `dn_tolerance=` adds a band about zero only when
you pass it: a half-width in metres, or `"declared"` for each slice's own
`eps_DN`, the width the classification uses. `native_overlay=True` adds EFIT's own `DRSEP` where it
is a signed separation. To inspect one slice, use the flux map with
`overlay=["d_r_sep"]` (`vaft.omas.plot_equilibrium_field_psi(ods,
time_slice=i, overlay=["boundary", "d_r_sep"])`) or call
`build_equilibrium_section(..., separatrix_balance=True)`. Both draw the
primary and secondary separatrices with their X-point roles, the common
outboard reference height, and the `R_U`/`R_L` crossings the value is formed
from.

Boundary topology is inferred from the flux map without machine-specific
geometry. Stationary points are classified by the Hessian determinant; a
saddle becomes an active X-point only if its flux matches the boundary within
a curvature- and grid-dependent window and the confined region reaches it.
Irrelevant numerical saddles remain in `x_points` with `active=False`.
A reconstruction often traces its boundary a fraction of a percent inside the
separatrix. When no saddle passes the flux window, a vacuum-side saddle that
the source LCFS itself runs into, with a flux offset of at most
`BOUNDARY_FLUX_OFFSET_LIMIT` (1 % of the axis-to-boundary flux, or the
caller's `flux_tolerance`), is therefore active. The exception is when the
LCFS rests on the wall anywhere away from that saddle. Only the nearest such
saddle in flux is taken, so a resolved secondary null stays secondary. In that case the wall sets the boundary. Without this rule a
coarse g-file of a diverted plasma came out limited (#2324). When it applies,
`topology_evidence["caveat"]` records it, so the numerical caveat stays
separate from the physical classification.
A diverted boundary yields upper single-null, lower single-null, or
double-null topology. A wall-contacting LCFS without an active X-point is
limited; a clipped region, missing wall, or indeterminate boundary is
`AMBIGUOUS` with a reason.

**Double null is a declared tolerance, not a grid effect.** When a diverted
boundary has both an upper and a lower X-point, its class comes from the
signed separation:
- `|dRsep| <= eps_DN` is a double null;
- `dRsep < -eps_DN` is a lower single null;
- `dRsep > +eps_DN` is an upper single null.

`eps_DN = 0.005 a` by default (`DOUBLE_NULL_TOLERANCE_FRACTION`,
`double_null_tolerance=` per call). That is about 1.5 mm on VEST, the scale of
the published few-millimetre DN band. Only the X-points inside the band are
active, so the other one is `secondary` however close its flux. Both
`eps_DN` and its fraction are recorded in `topology_evidence`.

The grid's dRsep resolution (`d_r_sep.quality["resolution_m"]`) is an
uncertainty on the number, never a class boundary. When it exceeds `eps_DN`,
`topology_evidence["topology_unresolved_on_grid"]` is set. With only one
relevant X-point, the single null follows that X-point's side. The scan
classifier applies the same rule. Its `NEAR_NULL` stays a tag for a
*non-diverted* boundary approaching a null.

The branches, their category, and where each starts in the code. **Status** follows the acceptance
audit of the equilibrium-representation framework (provenance: #1201): *met* means a public API plus a test or documentation demonstrates
it.

| Branch | Category | Canonical entry points | Status |
| --- | --- | --- | --- |
| Radial coordinates | coordinate | `vaft.process.derive_radial_coordinates`, `vaft.process.MappedPositions`, `vaft.process.psi_to_radial` (midplane radii) | partly met |
| Poloidal / magnetic coordinates | coordinate | `vaft.process.straight_field_line_map` (native PEST), `vaft.process.straight_field_line_tables` (read DCON/GPEC), `vaft.formula.generalized_straight_field_line_angle`, `vaft.formula.sfl_toroidal_angle_shift` | partly met |
| Physical-space views | projection | `Profile1D` and `Field2D` in `vaft.plot`, `vaft.plot.equilibrium_geometry_topview`, `vaft.plot.Geometry3DLayers` | partly met |
| Diagnostic projections | projection | `vaft.omas.camera_projection_for`, `vaft.omas.compute_camera_visible_efit_overlay` | partly met |
| Compact geometric representations | representation | `vaft.process.fit_miller_surface`, `vaft.process.fit_fourier_surface`, `vaft.process.evaluate_fourier_surface`, `vaft.data.MXHChebyshevRepresentation` | Miller and Fourier met |
| Analytic hierarchy | representation | `vaft.process.solovev_to_equilibrium`, `vaft.process.solovev_example`, `vaft.process.guazzotto_freidberg_to_equilibrium`, `vaft.process.fit_solovev` | partly met |
| Kinetic / gradient representations | derived quantity | `vaft.process.profile_gradients.profile_gradient`, `vaft.process.profile_gradients.radial_coordinate_map`, `vaft.formula.normalized_gradient_scale_length`, `vaft.data.SyntheticKineticProfiles`, `vaft.data.GradientProfile` | met: process layer and `*_profile_gradient` views |
| Boundary / topology | derived quantity | `vaft.process.derive_boundary_representation`, `vaft.data.BoundaryRepresentation`, `vaft.data.Topology`, `vaft.process.contour_shaping_observables` | shape vs topology met |
| Perturbed / helical | representation | `vaft.process.MagneticIslandSpec`, `vaft.process.magnetic_island_topology`, `GpecCylindricalOutput` in `vaft.code.gpec` | partly met |
| Conventions (all branches) | solver convention | `vaft.data.EquilibriumConvention`, `vaft.process.convert_cocos`, `vaft.process.make_equilibrium_field_interpolator` | partly met |

The per-function pages are under [Process reference]({{ '/reference/process/' | relative_url }}),
[Formula reference]({{ '/reference/formula/' | relative_url }}) and the
[Plot reference]({{ '/reference/plot/' | relative_url }}).

## The provenance thread

Every object derived from an equilibrium should point back to the same state. Five things identify
that state, and each has a place in the code:

| Thread | Where it lives |
| --- | --- |
| source | `EquilibriumData.metadata`, `EquilibriumConvention.source`; `DerivationProvenance.source_type` and `.source_fields` |
| time | `EquilibriumData.time`; `DerivationProvenance.source_time` |
| COCOS and flux unit | `EquilibriumData.convention.cocos` and `.psi_per_radian`; `DerivationProvenance.convention` |
| method | `DerivationProvenance.method`, `.interpolation`, `.fit_range`, `.radial_coordinate` |
| residual | `DerivedValue.quality`; `MillerFitResult` / `FourierFitResult` errors; `SolovevFit.metrics`; camera `reproj_mean_px` |

Same shot and time does not mean the same equilibrium. The package also ships a standalone 39915
g-file at 319 ms, which is a different EFIT run stored per radian. The source record, not the
timestamp, identifies the state.

The check below runs on the packaged sample. It asserts the COCOS instead of trusting it, then
confirms that each derived object still names the same time and convention.

```python
index = int(np.argmin(np.abs(np.asarray(ods["equilibrium.time"]) - 0.319)))
eq = vaft.process.as_equilibrium(ods, time_index=index, convention=11)
assert eq.convention.cocos == 11 and eq.convention.psi_per_radian is False   # psi in Wb

coords = vaft.process.derive_radial_coordinates(eq)
for name, item in coords.items():
    p = item.provenance
    assert item.available, item.reason
    assert abs(p.source_time - eq.time) < 5e-4 and p.convention.cocos == eq.convention.cocos
    print(f"{name:10s} {item.definition:55s} [{p.method}]")

miller = vaft.process.fit_miller_surface(eq.lcfs)
fourier = vaft.process.fit_fourier_surface(eq.lcfs, modes=6)
print("Miller  nRMS", round(miller.normalized_rms_error, 4), "accepted", miller.accepted)
print("Fourier nRMS", round(fourier.normalized_rms_error, 4), "angle", fourier.surface.angle_convention)
print("Miller provenance carries a convention:", miller.provenance.convention is not None)  # False: a bare contour has no convention

eq_rad = vaft.process.convert_cocos(eq, 1)                  # same state, psi per radian
print("flux-span ratio", (eq.psi_boundary - eq.psi_axis) / (eq_rad.psi_boundary - eq_rad.psi_axis))  # 2*pi
```

The last lines show where the thread breaks. A Miller fit of a bare contour carries no time or
convention, by design: a contour alone does not define one, so the caller has to keep them.
`fit_miller_sequence`, which fits the surfaces of an equilibrium, attaches that equilibrium's
convention to every nested fit.

The whole chain is `notebooks/equilibrium_representation_reference.ipynb`. It takes the 39915
slice at 0.319 s through the four radial coordinates, the R–Z map, a PEST grid with a $q$
residual, Miller and Fourier fits, $a/L_T$ in four conventions, rational surfaces, a prescribed
island with a field-line check, a 3-D embedding and a camera projection, and checks source, time,
COCOS and flux unit at each step. The GPEC response step is missing because no GPEC output is
packaged.

## dRsep sign migration (#2325)

**What changed.** VAFT v0.9.0 and earlier published `d_r_sep` as upper minus
lower. From PR #2326 on `develop` (first released after v0.9.0) it is lower minus
upper, the DIII-D/EFIT sign. The X-point selection and the availability rule
changed in the same PR. A limited or ambiguous boundary is no longer an
available balance sample, and interior saddles are never used. So an old value
can differ from a new one by more than its sign.

The topology class can change too. When a diverted boundary has both an upper
and a lower X-point, DN, LSN and USN are now decided by the signed dRsep against
$\epsilon_{\rm DN} = 0.005\,a$ ($|dR_{\rm sep}| \le \epsilon_{\rm DN}$ is a double
null), not by the grid's flux window. So a stored `double_null` may come back as
`lower_single_null` or `upper_single_null`, and the other way round. When the two
rules disagree, the canonical representation records the flux-window class in
`topology_evidence["flux_window_topology"]`. That evidence lives on
`BoundaryRepresentation` (and on `TopologyReport.representation` in memory). It
is not written into `case_manifest.json`.

**Telling old from new.** Every carrier of the value now states its convention:

| Carrier | Old (upper − lower) | New (lower − upper) |
| --- | --- | --- |
| `BoundaryRepresentation.d_r_sep.definition` | starts `R_out(psi_X,upper)-R_out(psi_X,lower)` (` at Z=Z_axis` only on available values) | `R_out(psi_X,lower)-R_out(psi_X,upper) at Z=Z_axis` |
| `TopologyReport.to_dict()` / `case_manifest.json` `topology` | no `d_r_sep_convention` key | `d_r_sep_convention: "lower_minus_upper"` |
| Free-boundary scan manifests | `schema_version: 1` (also kept by a case whose re-classification failed, see below) | `schema_version: 2` |
| EFIT a-file `DRSEP` | always the EFIT sign (cm, 40 cm sentinel) | unchanged; never a VAFT value |
| TES `DRSEP` (RESULT in m, a-file in cm) | always lower − upper, on `Z = 0` | unchanged |

A bare number with none of these markers has no recoverable convention. Treat
it as unknown and regenerate it. Do not guess its sign from a date.

**What was stored.** This audit was done on 2026-11-25. It checked `~/runs` on
the development Mac, vestserver and the tdst cluster, plus the repository's
notebooks.

| Consumer | Old signed value persisted? | Action |
| --- | --- | --- |
| `BoundaryRepresentation.d_r_sep` | No; derived on demand | Sign follows the code; nothing to migrate |
| `TopologyReport.d_r_sep` → `case_manifest.json` | Only in free-boundary scan workdirs; none exist on any audited machine | Resume re-classifies (below) |
| `case_manifest.json` `topology` class (`double_null` / `lower_single_null` / `upper_single_null`) | Persisted in scan workdirs (none on any audited machine) | May change class under the $\epsilon_{\rm DN}$ rule as well as sign; resume re-classifies pre-#2325 reports, and the flux-window class is in the representation's `topology_evidence["flux_window_topology"]` |
| `FreeBoundaryScan` jump flags (`d_r_sep_jump_m`, `d_r_sep_m` threshold) | Absolute values | None |
| `TESConfig.drsep` | Input `(0, 0.0)`; TES never uses the target | None; TES output already uses the EFIT sign |
| EFIT a-files / `vaft.data.aeqdsk` `drsep` | Native EFIT value (cm). `AEQDSK.to_omas` stores it in EFIT ODS products at `equilibrium.code.parameters.time_slice.{i}.aeqdsk.drsep` | Kept separately, never re-signed; it was always the EFIT sign |
| IMAS/OMAS equilibrium products, HSDS, FileDB | No VAFT-derived `d_r_sep` was written (checked at the pre-#2326 baseline f878d31ae); the only dRsep there is EFIT's native `aeqdsk.drsep` above | Phase D adds a mapping with its own definition |
| Notebook outputs (`edge_and_boundary_representation`) | The old definition string | Re-executed |

**Regenerating.**

* *Free-boundary scans.* Run the same scan with `run(resume=True)`. A case
  manifest without `d_r_sep_convention` is re-classified from its own g-file,
  without re-solving, and rewritten at schema version 2. If that
  re-classification fails, the stored report is kept. Its old value moves to
  `d_r_sep_upper_minus_lower` and `d_r_sep` becomes `None`. That manifest keeps
  `schema_version: 1`, because its topology still comes from the old classifier. An old-sign value is
  never placed next to new ones in the jump check.
* *Your own stored values.* Recompute them with
  `derive_boundary_representation` from the source equilibrium. If the source is
  gone and the old number must be used, negate it explicitly in your own code,
  record that you did, and keep it out of comparisons with values from limited
  or ambiguous slices. VAFT never does this for you.

No production data was modified by #2325, and none needs to be.

## Public equilibria from other machines

`vaft.data.public.load_public_equilibrium(device)` fetches one audited third-party equilibrium,
checks its SHA-256 against the pinned revision and returns an ODS with a provenance record
(producer, licence, attribution obligations, revision, selection rule and convention evidence).
A source is listed only when the licence of its *data* was read at the level of the file
or Zarr group; a software licence or a readable URL does not count.

| Device | Artefact | Data licence | What it carries |
| --- | --- | --- | --- |
| VEST | packaged sample 39915 | VAFT reference | full EFIT |
| TCV | TCV-X21 `65402_t1.eqdsk` | CC BY 4.0 | full g-file, experimental reference |
| DIII-D | Fusion Equilibrium Challenge, `diii_d_train` record | CC BY 4.0 | flux map, LCFS, q95 and βN only |
| MAST | FAIR-MAST level 2, shot 30420, `equilibrium` group | CC BY-SA 4.0 | EFIT++ flux map, LCFS, F, p, B0, q95 |
| STEP | OpenSTEP SPP-001 EB-CC flat-top JETTO g-file | CC BY 4.0 | full g-file, design |
| SPARC | SPARCPublic `sparc_1593` g-file | MIT (CFS), treated as the file's licence | full g-file, design |
| ITER | ITER Organization IMAS example, Zenodo 17062700, scenario 53298 (DD3 netCDF) | CC BY 4.0 | full IMAS equilibrium, modelled 15 MA / 5.3 T JINTRAC scenario |

JET and MAST-U are in `EXCLUDED_EQUILIBRIUM_SOURCES` and raise `EquilibriumLicenceError`: the
redistribution rights of their underlying data (FUSE.jl samples) were not established. MAST does
not stand in for MAST-U. ITER is read from the ITER Organization's own CC BY 4.0 release, not from
the FUSE ITER sample; only its equilibrium IDS is returned.

The adapters construct nothing a source does not ship. The DIII-D record has no F, p, q or
toroidal field, so those stay missing and `as_equilibrium` reads no B0. FAIR-MAST stores q on a
midplane coordinate rather than on ψ_N, so only q95 is mapped. Values are copied apart from the 2π
that takes a per-radian flux into the ODS's weber ψ. A few fields are derived from shipped data and
are named as such in the ODS comment: the DIII-D axis and boundary flux and its Ip (interpolated from
the flux map, the LCFS and the magnetics current), and the MAST ψ grid of the 1-D profiles. A COCOS
index is written only when one index is pinned. `public_equilibrium_provenance(results)` tabulates the producer, licence,
attribution, share-alike obligation, revision, hash and selected slice of whatever was loaded.
DIII-D and MAST need `pip install 'vaft[public]'` (pyarrow).

## Gaps

These are the items the audit grades *not met* or *partly met*. `Open: #N` names the open issue that
tracks an item; "unowned" means no issue other than the framework umbrella (#1201) tracks it.

**Partly met**

* Radial coordinates:
  * The process layer names coordinates `psi_n` / `rho_*_n`, while profiles and plots use
    `*_norm`.
  * The packaged 39915 ODS stores $\sqrt{\psi_N}$ under `profiles_1d.rho_tor_norm`. The plot
    recipe detects this with `vaft.data._derived.is_rho_pol_proxy`, but a direct reader of the
    leaf does not (unowned).
* Geometric radii.
  * `r_minor`, `r_minor_norm` and `r_center` are defined in
    `vaft.process.profile_gradients.RADIAL_COORDINATES`.
  * The older tuples in `vaft.plot` and `vaft.process.profile` are not unified with it.
  * `vaft/plot/onedim.py` still uses $r - r_{axis}$.
* Flux coordinates. The native map is PEST only. There is no direct inverse
  $(\psi,\theta^*)\to(R,Z)$, no Jacobian output, no native Boozer or Hamada map (only the
  per-surface formulas), and no closure or Jacobian residual on the map (Open: #472).
* Angle identity on the read path:
  * `straight_field_line_tables` returns bare `(lab, sfl)` tuples.
  * `vaft/machine_mapping/mhd_linear.py` defaults an unrecorded Jacobian to `"hamada"` (unowned).
* On-surface view. There is no first-class $f(\theta \mid \psi)$ view; the notebook builds one
  from `StraightFieldLineMap.surface()` (unowned).
* Projections:
  * There is no projection abstraction and no general 3-D embedding. `sweep_toroidal` is a camera
    helper that works in centimetres and calls the toroidal angle `theta`.
  * The camera overlay reads raw ODS paths instead of going through `as_equilibrium`.
  * The camera's toroidal frame is not reconciled with the port frame (Open: #746).
* Compact representations:
  * `MillerSurface` mixes geometry with $q$, shear and $\alpha$.
  * `BoundaryRepresentation.fourier_coefficients` and `MXHChebyshevRepresentation` do not record
    their angle convention (unowned).
* Flow equilibria. `EquilibriumData` has no governing-equation field. A Guazzotto–Freidberg flow
  case is kept distinct only because exporting it raises.
* Code presets. TGLF and CGYRO resolve fixed. GS2 and GKW resolve only the configurations their
  manuals fix, and GENE resolves only from the run's own metadata.
* Advanced divertors. Snowflake, X-divertor and Super-X exist only as a TES input (Open: #950).
* Islands and perturbations (unowned; the prescribed island itself is `vaft.process.magnetic_island.MagneticIslandSpec`):
  * The solver-derived island separatrix is reconstructed only inside the plot backend.
  * No island record says whether it is prescribed or solver-derived.
  * There is no public real-space or diagnostic-space projection of a complex GPEC perturbation.
* Conventions:
  * A default-constructed record falls back to Wb/rad (Open: #603).
* Discovery. No API lists the available coordinates, projections and representations with their
  required source data (unowned).

Three audit findings no longer apply:

* Nested Miller fits carry the equilibrium's angle convention (`fit_miller_sequence` attaches it);
  a bare-contour fit is convention-free by design.
* The kinetic plot recipes label $\sqrt{\psi_N}$ as such, not as $\psi_N$.
* `make_equilibrium_field_interpolator` reads the flux convention from the record instead of
  assuming Wb/rad when no COCOS is given.

## See also

* [Equilibrium and kinetic profiles]({{ '/workflows/equilibrium-kinetic-profiles/' | relative_url }}):
  radial mapping of kinetic channels.
* [Geometric approximations]({{ '/reference/geometric-approximations/' | relative_url }}): slab,
  cylinder and torus as model geometries, which are a different axis from the representations here.
* [Scientific diagrams]({{ '/reference/diagrams/' | relative_url }}): the tokamak-geometry and
  straight-field-line sections.
* Notebooks: `equilibrium_representation_reference.ipynb`, `edge_and_boundary_representation.ipynb`,
  `compact_equilibrium_representation.ipynb`, `local_miller_equilibrium_fitting.ipynb`,
  `analytic_solovev_equilibrium.ipynb`, `analytic_island_model_and_synthetic_response_model.ipynb`.
