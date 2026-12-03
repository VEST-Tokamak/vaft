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

Each figure shows the mechanism first and its quantitative consequence second.

**Rings keep the total current and the centroid.** `toroidal_current_filament` has four panels:

- (a) one filament, drawn as a ring in 3-D;
- (b) the continuous Solov'ev $J_\phi$, darker where it is larger. In this family $J_\phi$ depends on
  $R$ only, hence the vertical bands;
- (c) the same current lumped into 24 rings, one per cell of a 4 × 6 lattice;
- (d) one boundary cell of (c), magnified.

Panel (d) is the mechanism. The plasma covers only part of the cell, so the ring carries the current
that is actually there and sits at its current-weighted centroid, not at the cell centre:

$$
I_k = \int_\mathrm{cell} J_\phi\,dA, \qquad
(R_k, Z_k) = \frac{1}{I_k}\int_\mathrm{cell} (R, Z)\,J_\phi\,dA .
$$

- **Kept:** $\sum_k I_k = I_p$ and the current centroid, exactly.
- **Lost:** how $J_\phi$ is distributed inside each cell, so the second and higher moments. The second
  moments shrink by the variance inside each cell.

Dot area is proportional to the ring current. The two outboard corner cells hold almost no current
(0.04 % of $I_p$ each), so they are drawn at a minimum size.

The magnetic axis (dot) belongs to the reference equilibrium; the rings do not keep it. The current
centroid (cross) lies 73 mm inboard of the axis, because the centroid is a moment of $J_\phi$ while the
axis is the extremum of $\psi$.

![toroidal current filament]({{ '/assets/diagrams/toroidal_current_filament.svg' | relative_url }})

**Every sensor sees every source.** `current_filament_magnetic_response` places the 24 plasma rings
inside a toy vessel with four PF coils, a passive wall cut into 12 ring elements, six flux loops
(L1–L6) and eight poloidal-field probes (P1–P8).

Every source acts through the same ring Green function, so the signals superpose linearly:

$$
s_i = \sum_j G_{ij} I_j, \qquad
\mathbf{s} = \mathbf{G}_p\mathbf{I}_p + \mathbf{G}_c\mathbf{I}_c + \mathbf{G}_w\mathbf{I}_w .
$$

Here $G_{ij}$ is the response of sensor $i$ to a unit current in source $j$, in Wb/A for flux loops
(full weber) and T/A for probes. The blocks $\mathbf{G}_p$, $\mathbf{G}_c$ and $\mathbf{G}_w$ are the
plasma, PF-coil and wall columns.

- **Reading the matrix.** A column is one source seen by every sensor; a row is one sensor seeing
  every source. One column (PF2, green) and one row (P3, purple) are outlined both in the matrix and on
  the geometry, and the two sketches below the matrix draw exactly these two readings.
- **Colour.** The plotted value is $G_{ij}/\max_j|G_{ij}|$, which is dimensionless: each row is
  divided by its largest $|G_{ij}|$. Wb/A and T/A are the row units before normalization. The colours
  compare sources within a row, not one sensor with another.
- **Coefficient, not contribution.** The colour is a coefficient per ampere. What sensor $i$ receives
  from source $j$ is $G_{ij} I_j$, so a pale column carrying a large current can still dominate the
  signal, and two equally dark cells need not contribute equally.
- **Column order.** Plasma rings come first, by lattice column and then row. The PF coils follow, top
  to bottom, then the wall elements, counter-clockwise from the bottom inboard corner.
- **Probes.** A probe reads $(B_R, B_Z)$ projected on its sensitive axis. The arrow marks the positive
  direction. The IMAS Data Dictionary measures that axis angle clockwise from $+R$
  (`vaft.formula.magnetics.probe_axis`).

The forward problem, from known currents to signals, is a matrix product and has a unique answer. The
inverse problem, reconstruction, asks for 40 currents from 14 signals. It has no unique answer without
constraints such as measured coil currents, a wall model or a parametrized plasma current. Issue #1795
tracks separating the plasma from the PF and wall parts.

![magnetic response]({{ '/assets/diagrams/current_filament_magnetic_response.svg' | relative_url }})

**An ideal ring is singular on itself; a finite core is not.**
`filament_singularity_regularization` follows a single ring of radius $R = 0.4$ m. It compares the
ring with a uniform core of radius $a = 5$ mm ($R/a = 80$). Every distance $d$ is measured straight
up from the ring.

The top row is the mechanism. Close to the ring ($d \ll R$) a short piece of it looks like a straight
wire, shown as a cross-section with the current into the page. Ampère's law on a loop of radius $d$
around it gives

$$
B(d) = \frac{\mu_0\, I_\mathrm{enc}(d)}{2\pi d},
\qquad
I_\mathrm{enc} =
\begin{cases}
I & \text{ideal filament, every } d,\\
I\,(d/a)^2 & \text{uniform core, } d < a .
\end{cases}
$$

- **The ideal ring diverges.** The loop always encloses all of $I$, so $B \propto 1/d$, shown in units
  of $B_a = \mu_0 I/(2\pi a)$. Its flux grows without bound as $\mu_0IR(\ln(8R/d) - 2)$. Here $\psi$ is
  the total flux in Wb through the circle at height $d$, not the flux per radian.
- **The core stays finite.** Inside the core the loop encloses a shrinking share of the current, so
  $B \propto d$ and the flux stays finite. Outside, the two are identical.
  `vaft.formula.green.straight_filament_core_field` gives this uniform straight core.
- **The red dots** are the same core sampled as 2,560 rings. They follow the core, not the ring.
  Inside the core the rings add only an $O(a/R)$ toroidal-curvature correction.

The solid curves are the exact toroidal ring; the dashed curves are the local straight-core
approximation, valid for $d \ll R$ with corrections $O(d/R)$.

Why it matters: a ring Green function cannot be evaluated at its own source. Near-source sensors and
self-terms need a finite core, and the self-inductance of a ring follows from the current-weighted mean
flux of that core: $L = \mu_0R(\ln(8R/a) - 7/4)$.

![singularity and regularization]({{ '/assets/diagrams/filament_singularity_regularization.svg' | relative_url }})

**Fractional cell weights suppress the lattice-phase error.** `filament_lattice_phase_error` places
the same core on a square lattice of spacing $h$, with one ring per cell at the cell centre carrying

$$
I_k = J_\phi\,h^2\,w_k, \qquad J_\phi = \frac{I}{\pi a^2}.
$$

The cell weight $w_k$ is either

- **binary:** $w_k = 1$ if the cell centre is inside the core, else 0;
- **fractional:** $w_k = A_{k,\mathrm{inside}}/h^2$, the area fraction inside the core
  (`fractional_cell_weights_from_boundary`, here with 32 × 32 sub-samples per cell).

The left side is the mechanism. The same core is drawn under the lattice at two shifts: only the grid
moves, and binary weights take in a different set of cells. One real boundary cell is magnified: binary
counts it whole, fractional counts the 68 % that lies inside. The total current is not renormalized.

The right side is the consequence, as the lattice slides diagonally by one spacing with $h = a/3$: a
shift $s$ moves every cell by $s$ along both $+R$ and $+Z$, from $s = 0$ to $s = h$. The
top chart is the total-current error; the bottom chart is the error in $\psi$ at $d = 1.5a$, outside
the core, against a polar lattice of 23,040 rings.

- **Binary weights:** the total current swings from −8.0 % to +6.1 %, and $\psi$ follows it, from
  −8.6 % to +5.9 %.
- **Fractional weights:** the total current stays within 0.04 % and $\psi$ within 0.07 %.
- **Binary refined to $h = a/8$:** $\psi$ still reaches −1.7 %.

Most of the binary $\psi$ error is the total-current error. Fractional weights fix the total current,
which is why they suppress most of the error. They do not remove all of it: the rings still sit at cell
centres, so the ring positions and the higher moments of the current still change with the shift. That
residual, the $\psi$ error minus the current error, is at most 1.2 % for binary weights and 0.04 % for
fractional weights.

![lattice phase error]({{ '/assets/diagrams/filament_lattice_phase_error.svg' | relative_url }})

References: J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999), Secs. 5.3 and 5.5;
W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed., McGraw-Hill (1968), Secs. 7.10 and 8.10.
