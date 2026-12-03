## Current filament methods: the equivalent ring, its response and its singularity

A toroidal current filament is a coaxial ring of zero cross-section carrying a current $I_k$ at
$(R_k, Z_k)$. Filament methods replace a distributed toroidal current by a set of such rings. The
rings are a numerical representation of the current, not a measured profile: a ring current is not
$J_\phi$, and a ring set says nothing about pressure or $q$. The forward model is
`vaft.process.equilibrium.filament_flux_and_field`. It sums the exact ring Green functions
`green_psi_exact` and `green_br_bz_exact`, and it requires `psi_per_radian` to say whether the
returned flux is in Wb (the IMAS storage) or Wb/rad. `discrete_current_moments` gives the total
current, centroid and central moments of a ring set in the same `CurrentMomentRepresentation` that
`derive_current_moments` gives for a gridded $J_\phi$. These are geometric moments of the current;
the magnetic (Shafranov) moments are issue #943 Part B. All three figures use the limited analytic
Solov'ev equilibrium of `solovev_example` as the distributed truth.

```python
vaft.diagram.toroidal_current_filament()
vaft.diagram.current_filament_magnetic_response()
vaft.diagram.filament_singularity_regularization()
```

`toroidal_current_filament` lumps the Solov'ev current into rings on a coarse lattice. Each ring sits
at its cell's current centroid, so the total current and the centroid are exact; the second moments
shrink by the variance inside each cell. The current centroid is a moment of $J_\phi$, and the
magnetic axis is the extremum of $\psi$, so the two need not coincide. Here they are 73 mm apart,
with the current weighted to the inboard side; in panel (c) each dot's area is proportional to its ring current, so the lumped rings keep that weighting. The rings stand for the current; their individual
currents and positions are not a measured $J_\phi$. The Solov'ev current density depends on $R$
only, which is why panel (b) is shaded in vertical bands, darker where $J_\phi$ is larger.

![toroidal current filament]({{ '/assets/diagrams/toroidal_current_filament.svg' | relative_url }})

`current_filament_magnetic_response` draws the computed response of flux loops and poloidal-field
probes to a unit current in every source: the plasma rings, four PF coils and a passive wall cut into
ring elements. Each source enters through the same ring Green function (full weber), and column $j$
holds the signals of a unit current in source $j$ alone, each row scaled by its largest entry. A sensor
reads the sum over all columns. A probe reads $(B_R, B_Z)$ projected on its sensitive axis, whose
angle the IMAS Data Dictionary measures clockwise from $+R$ (`vaft.formula.magnetics.probe_axis`).
The contours are the flux of the plasma rings alone, drawn outside the plasma; the measured flux adds
the PF and wall terms. The plasma part is therefore found only after the PF and wall currents are
accounted for (#1795 tracks separating them).

![magnetic response]({{ '/assets/diagrams/current_filament_magnetic_response.svg' | relative_url }})

`filament_singularity_regularization` shows why an ideal ring cannot stand for the current near itself.
Its field grows as $1/d$ and its flux logarithmically, towards $\mu_0IR(\ln(8R/d) - 2)$ for $d \ll R$.
The panels use $R = 0.4$ m and $a = 5$ mm, with every distance measured straight up from the ring and
the field in units of $B_a = \mu_0 I/(2\pi a)$. This is a local picture, not the toroidal solution;
corrections are $O(d/R)$. `vaft.formula.green.straight_filament_core_field`
gives the uniform straight core of radius $a$, which is linear inside and identical to the line current
outside. Embedded in a ring, it reproduces the thin-ring flux outside, and its current-weighted mean
gives the ring self-inductance $\mu_0R(\ln(8R/a) - 7/4)$. The same core sampled as 2,560 rings follows
the core, not the ring; inside the core the rings add only the ring's own $O(a/R)$ toroidal-curvature
correction. A core represented by a lattice of rings has an error that depends on where the lattice
falls (its phase). Panel (c) shows the flux error at $d = 1.5a$ against a reference of 23,040 rings, as
a square lattice of rings at cell centres slides diagonally by one spacing $h$. A binary lattice counts
a cell whole if its centre is inside the core. Counting each cell by its area inside the core
(`fractional_cell_weights_from_boundary`) reduces that error far more than refining a whole-cell lattice does.

![singularity and regularization]({{ '/assets/diagrams/filament_singularity_regularization.svg' | relative_url }})

References: J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999), Secs. 5.3 and 5.5;
W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed., McGraw-Hill (1968), Secs. 7.10 and 8.10.
