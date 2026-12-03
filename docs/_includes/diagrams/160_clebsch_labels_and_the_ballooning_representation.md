## Clebsch labels and the ballooning representation

These figures go from straight-field-line coordinates to the local, field-aligned and ballooning
descriptions that high-$n$ stability and turbulence models use. The formulas are
`field_line_label`, `s_alpha_curvature_drive` and `s_alpha_ballooning_solution` in
`vaft.formula.stability`, on the circular $s$–$\alpha$ model.

```python
vaft.diagram.clebsch_field_line_label(q=2.5)
vaft.diagram.ballooning_curvature_drive()
vaft.diagram.ballooning_newcomb_test()
vaft.diagram.ballooning_harmonic_envelope(n=20)
vaft.diagram.ballooning_workflow()
```

| | |
| --- | --- |
| ![Clebsch]({{ '/assets/diagrams/clebsch_field_line_label.svg' | relative_url }}) | ![curvature]({{ '/assets/diagrams/ballooning_curvature_drive.svg' | relative_url }}) |
| ![Newcomb test]({{ '/assets/diagrams/ballooning_newcomb_test.svg' | relative_url }}) | ![harmonics]({{ '/assets/diagrams/ballooning_harmonic_envelope.svg' | relative_url }}) |

![workflow]({{ '/assets/diagrams/ballooning_workflow.svg' | relative_url }})

| Diagram | Concept |
| --- | --- |
| `clebsch_field_line_label` | A field line is where $\psi$ = const meets $\alpha = \phi - q\theta$ = const. In `helical_phase`'s left-handed $(\psi, \theta, \phi)$, with $\psi$ rising outward and $\mathbf B$ along $+\phi$, $\mathbf B \propto \nabla\psi\times\nabla\alpha$. Right-handed coordinates give the Connor–Hastie–Taylor form $\nabla\alpha\times\nabla\psi$ |
| `ballooning_curvature_drive` | Normal curvature $\cos\theta > 0$ (bad, outboard, shaded) once per $2\pi$ period of the covering space, and the total drive $K = \cos\theta + \Lambda\sin\theta$. Its outer lobes come from the geodesic term, which grows with the local shear. Also shown with $\theta_0$ |
| `ballooning_newcomb_test` | Newcomb's test on the marginal solution $F(\theta)$: it stays positive (stable), crosses zero (unstable), or is positive again beyond $\alpha_2$ (second stability). These are not localised eigenfunctions |
| `ballooning_harmonic_envelope` | $a_m = \hat F(m - nq)$ for a stated model envelope: many coupled harmonics around $nq$. Their sum oscillates at $m \approx nq$ under the envelope, localised outboard |
| `ballooning_workflow` | Straight-field-line coordinates → field-line label → field-aligned → ballooning / flux tube, and the infinite-$n$ path. A finite-$n$ global calculation keeps what that path drops |

The straight-field-line coordinates they start from are in the section above (`sfl_coordinate_taxonomy`).
The resulting $(s, \alpha)$ stability diagram is `s_alpha_ballooning`.


### Field-aligned basis, flux tube, shear, and the ballooning eigenfunction

- `field_aligned_basis` unrolls one flux surface. Its field lines are the lines of constant
  $\alpha = \phi - q\theta$. With $x = \psi$, $y = \alpha$ and $z = \theta$, two coordinates are constant along
  $\mathbf B$, so $\mathbf B\cdot\nabla = (\mathbf B\cdot\nabla z)\,\partial_z$.
- `flux_tube_patch` goes from a flux surface to one field line, then to its thin neighbourhood, then to the
  local $(x, y, z)$ box used by flux-tube gyrokinetic codes and by the sheared slab.
- `magnetic_shear_field_aligned` follows a mode along the line. With
  $k_x = k_y\hat s\theta$ (`ballooning_radial_wavenumber` at $\alpha = 0$, the $\Lambda$ of the $s$-$\alpha$ model),
  its phase fronts rotate: the sheared slab's $k_x(z) = k_{x0} + k_y\hat s z$, seen in the tokamak. The binormal
  period stays fixed, so the spacing across the fronts shrinks as $1/\sqrt{1+\hat s^2\theta^2}$; that growth of
  $k_\perp$ is the $(1+\Lambda^2)$ of line bending and inertia.
- `ballooning_eigenfunction` solves the $s$-$\alpha$ equation with inertia on the extended angle
  (`s_alpha_ballooning_eigenmode`). An unstable surface has a mode peaked at the outboard midplane (bad
  curvature) that decays within a few transits; a stable surface has only the continuum.

- `ballooning_transit_map` ties the extended angle to the cross-section: one poloidal circle per transit $k$,
  under $\theta = 2\pi k$, its outboard point (bad curvature) labelled with $F(2\pi k)$. The same point,
  revisited on every transit, carries less of the mode each time.
- `ballooning_boundary_conditions` puts the two ways of closing the field line side by side. The ballooning
  representation requires decay on the covering space, $F \to 0$ as $|\theta| \to \infty$. A flux tube joins
  its ends after one poloidal turn, and because $k_x = k_y\hat s\theta$ the rejoined end has a shifted $k_x$:
  twist and shift, named and not derived.
- `field_aligned_xpoint_limitation` draws lines of constant straight-field-line angle $\theta^*$
  ($d\theta^*/dl \propto 1/(R^2B_p)$) on the diverted toy equilibrium of the Grad–Shafranov diagrams. They are
  evenly spread in the core and crowd into the X-point near the separatrix, where $B_p \to 0$ and
  $q \propto \oint dl/(R^2B_p)$ diverges; outside it the lines are open and X-point-adapted coordinates take
  over. See also `sfl_coordinate_validity`.

```python
vaft.diagram.field_aligned_basis(q=2.5)
vaft.diagram.flux_tube_patch()
vaft.diagram.magnetic_shear_field_aligned(shear=1.0)
vaft.diagram.ballooning_eigenfunction()
vaft.diagram.ballooning_transit_map(transits=2)
vaft.diagram.ballooning_boundary_conditions(shear=1.0)
vaft.diagram.field_aligned_xpoint_limitation(n_theta=24)
```

| | |
| --- | --- |
| ![basis]({{ '/assets/diagrams/field_aligned_basis.svg' | relative_url }}) | ![eigenfunction]({{ '/assets/diagrams/ballooning_eigenfunction.svg' | relative_url }}) |

![flux tube]({{ '/assets/diagrams/flux_tube_patch.svg' | relative_url }})
![transits]({{ '/assets/diagrams/ballooning_transit_map.svg' | relative_url }})
![boundary conditions]({{ '/assets/diagrams/ballooning_boundary_conditions.svg' | relative_url }})
![X-point limitation]({{ '/assets/diagrams/field_aligned_xpoint_limitation.svg' | relative_url }})

![shear]({{ '/assets/diagrams/magnetic_shear_field_aligned.svg' | relative_url }})

### Ballooning formulations

How the reduced $s$–$\alpha$ equation follows from the general ballooning equation, and how DCON's $C_A$
and GPEC.jl's ballooning $\Delta'$ relate to it, is on
[Ballooning formulations]({{ '/reference/ballooning-formulations/' | relative_url }}).

```python
vaft.diagram.ballooning_formulation_hierarchy()
```

![ballooning formulations]({{ '/assets/diagrams/ballooning_formulation_hierarchy.svg' | relative_url }})

| Diagram | Concept |
| --- | --- |
| `ballooning_formulation_hierarchy` | The general equation either loses its geometry step by step (large aspect ratio, shifted circles, the $1 + \Lambda^2$ metric, the $\cos\theta + \Lambda\sin\theta$ curvature) to become the CHT equation VAFT solves, or keeps it, as DCON ($C_A$, stable when positive) and GPEC.jl ($\Delta'$, stable when negative, with poles) do. All three must share the normalisation of `shear_from_volume` and `ballooning_alpha_from_volume` before their boundaries can be compared |

