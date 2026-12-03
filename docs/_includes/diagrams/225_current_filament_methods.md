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
magnetic axis is the extremum of $\psi$, so the two need not coincide. Here they are 73 mm apart.

![toroidal current filament]({{ '/assets/diagrams/toroidal_current_filament.svg' | relative_url }})

`current_filament_magnetic_response` draws the computed response of flux loops and poloidal-field
probes to a unit current in every source: the plasma rings, four PF coils and a passive wall cut into
ring elements. Each source enters through the same ring Green function, so a sensor reads the sum
over all columns. The plasma part is therefore found only after the PF and wall currents are
accounted for (#1795 separates them).

![magnetic response]({{ '/assets/diagrams/current_filament_magnetic_response.svg' | relative_url }})

`filament_singularity_regularization` shows why an ideal ring cannot stand for the current near itself.
Its field grows as $1/d$ and its flux logarithmically. `vaft.formula.green.straight_filament_core_field`
gives the uniform straight core of radius $a$, which is linear inside and identical to the line current
outside. Embedded in a ring, it reproduces the thin-ring flux outside and the ring self-inductance on
average. A core represented by a lattice of rings has an error that depends on where the lattice
falls (its phase). Counting each cell by its area inside the core
(`fractional_cell_weights_from_boundary`) reduces that error far more than refining a whole-cell lattice does.

![singularity and regularization]({{ '/assets/diagrams/filament_singularity_regularization.svg' | relative_url }})
