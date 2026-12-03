## Current filament methods: the equivalent ring, its response, its singularity and its lattice

A toroidal current filament is a coaxial ring of zero cross-section carrying a current $I_k$ at
$(R_k, Z_k)$. Filament methods replace a distributed toroidal current with a set of such rings. The
rings are a numerical representation of the current, not a measured profile: a ring current is not
$J_\phi$, and a ring set says nothing about pressure or $q$.

- **Forward model.** `vaft.process.equilibrium.filament_flux_and_field` sums the exact ring Green
  functions `green_psi_exact` and `green_br_bz_exact`. Its `psi_per_radian` argument is required and
  sets whether the returned flux is in Wb (the IMAS storage) or Wb/rad.
- **Moments.** `discrete_current_moments` gives the total current, centroid and central moments of a
  ring set, in the same `CurrentMomentRepresentation` that `derive_current_moments` gives for a
  gridded $J_\phi$. These are geometric moments of the current. The magnetic (Shafranov) moments are
  issue #943 Part B.

All four figures take the limited analytic Solov'ev equilibrium from `solovev_example` as the
distributed truth.

```python
vaft.diagram.toroidal_current_filament()
vaft.diagram.current_filament_magnetic_response()
vaft.diagram.filament_singularity_regularization()
vaft.diagram.filament_lattice_phase_error()
```

**Rings keep the total current and the centroid.** `toroidal_current_filament` has three panels:

- one filament, drawn as a ring in 3-D;
- the continuous Solov'ev $J_\phi$, darker where it is larger. In this family $J_\phi$ depends on $R$
  only, hence the vertical bands;
- the same current lumped into 24 rings, one per cell of a 4 × 6 lattice.

Each ring sits at its cell's current centroid, not at the cell centre. That is why the rings in cells
cut by the plasma boundary are off-centre. This placement makes the total current and the centroid of
the ring set exactly those of $J_\phi$. The second moments shrink by the variance inside each cell.

Dot area is proportional to the ring current. The two outboard corner cells hold almost no current
(0.04 % of $I_p$ each), so they are drawn at a minimum size.

The current centroid (cross) lies 73 mm inboard of the magnetic axis (dot). The two measure different
things: the centroid is a moment of $J_\phi$, while the axis is the extremum of $\psi$. The
inboard-weighted current pulls the centroid inboard of the axis.

![toroidal current filament]({{ '/assets/diagrams/toroidal_current_filament.svg' | relative_url }})

**Every sensor sees every source.** `current_filament_magnetic_response` places the 24 plasma rings
inside a toy vessel with four PF coils, a passive wall cut into 12 ring elements, six flux loops
(L1–L6) and eight poloidal-field probes (P1–P8).

Every source acts through the same ring Green function, so the signals are linear:
$s_i = \sum_j G_{ij} I_j$. Here $G_{ij}$ is the response of sensor $i$ to a unit current in
source $j$, in Wb/A for flux loops (full weber) and T/A for probes.

- **Colour.** The matrix shows $G_{ij}$ with each row divided by its largest $|G_{ij}|$. The colours
  therefore compare sources within a row, not one sensor with another.
- **Column order.** Plasma rings come first, by lattice column and then row. The PF coils follow, top
  to bottom, then the wall elements, counter-clockwise from the bottom inboard corner.
- **Probes.** A probe reads $(B_R, B_Z)$ projected on its sensitive axis. The arrow marks the positive
  direction. The IMAS Data Dictionary measures that axis angle clockwise from $+R$
  (`vaft.formula.magnetics.probe_axis`).

The PF and wall columns are as large as the plasma columns. The plasma current can therefore be found
only after the PF and wall currents are accounted for. Issue #1795 tracks separating them.

![magnetic response]({{ '/assets/diagrams/current_filament_magnetic_response.svg' | relative_url }})

**An ideal ring is singular on itself; a finite core is not.**
`filament_singularity_regularization` follows a single ring of radius $R = 0.4$ m. It compares the
ring with a uniform core of radius $a = 5$ mm ($R/a = 80$). Every distance $d$ is measured straight
up from the ring.

- **The ring diverges.** Its field grows as $1/d$, shown in units of $B_a = \mu_0 I/(2\pi a)$. For
  $d \ll R$ its flux grows without bound as $\mu_0IR(\ln(8R/d) - 2)$. Here $\psi$ is the total flux
  in Wb through the circle at height $d$, not the flux per radian.
- **The core stays finite.** `vaft.formula.green.straight_filament_core_field` gives a uniform
  straight core: linear inside, identical to the line current outside. Embedded in a ring, it
  reproduces the thin-ring flux outside. Its current-weighted mean gives the ring self-inductance
  $\mu_0R(\ln(8R/a) - 7/4)$.
- **The red dots** are the same core sampled as 2,560 rings. They follow the core, not the ring.
  Inside the core the rings add only an $O(a/R)$ toroidal-curvature correction.

This is a local picture. Corrections are $O(d/R)$.

![singularity and regularization]({{ '/assets/diagrams/filament_singularity_regularization.svg' | relative_url }})

**Fractional cell weights remove the lattice-phase error.** `filament_lattice_phase_error` places
the same core on a square lattice of spacing $h$, with one ring per cell carrying $J h^2 w$. Here
$J = I/(\pi a^2)$ and $w$ is the cell weight:

- **binary weights:** a cell counts whole ($w = 1$) if its centre is inside the core;
- **fractional weights:** each cell counts by its area fraction inside the core
  (`fractional_cell_weights_from_boundary`).

The total current is not renormalized, so a binary lattice's total current changes as the lattice
moves.

The chart shows the error in $\psi$ at $d = 1.5a$, outside the core, as the lattice slides diagonally
by one spacing. The reference is a polar lattice of 23,040 rings. With $h = a/3$:

- binary weights swing from −8.6 % to +5.9 %;
- fractional weights stay within ±0.6 %.

That is better than a binary lattice refined to $h = a/8$, which reaches −1.7 %.

![lattice phase error]({{ '/assets/diagrams/filament_lattice_phase_error.svg' | relative_url }})

References: J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999), Secs. 5.3 and 5.5;
W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed., McGraw-Hill (1968), Secs. 7.10 and 8.10.
