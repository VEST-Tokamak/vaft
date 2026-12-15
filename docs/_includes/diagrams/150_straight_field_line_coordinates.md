## Straight-field-line coordinates

Straight field lines are a condition, not a coordinate system. The freedom the condition leaves is what
PEST, Boozer, Hamada and equal-arc fix in different ways. All four are members of one generalised
family, $\mathcal{J} \propto R^{p_R}/(B_p^{p_{Bp}}B^{p_B})$ (`vaft.formula.generalized_straight_field_line_angle`,
as in DCON/GPEC). The unwrapped picture of a straight field line is `unwrapped_flux_surface`.
Clebsch, field-aligned and ballooning coordinates are in
[Clebsch labels and the ballooning representation](#clebsch-labels-and-the-ballooning-representation).

```python
vaft.diagram.sfl_coordinate_grids()
vaft.diagram.sfl_coordinate_taxonomy()
vaft.diagram.sfl_fourier_convergence()
```

![grids]({{ '/assets/diagrams/sfl_coordinate_grids.svg' | relative_url }})

| | |
| --- | --- |
| ![taxonomy]({{ '/assets/diagrams/sfl_coordinate_taxonomy.svg' | relative_url }}) | ![spectra]({{ '/assets/diagrams/sfl_fourier_convergence.svg' | relative_url }}) |

| Coordinate | $(p_{Bp}, p_B, p_R)$ | Geometric $\phi$ kept | Also simplified | Typical use |
| --- | --- | --- | --- | --- |
| PEST | $(0, 0, 2)$ | yes | the toroidal angle | classical MHD stability |
| Boozer | $(0, 2, 0)$ | no ($\zeta = \phi + \nu$) | $\mathcal{J} \propto B^{-2}$, the $B$ spectrum | orbits, neoclassical, 3-D |
| Hamada | $(0, 0, 0)$ | no | flux-function Jacobian; current lines straight too | MHD stability |
| equal-arc | $(1, 0, 0)$ | no ($\zeta = \phi + \nu$) | uniform poloidal sampling | numerical representation |

* **Same equilibrium, different grids.** All four panels of `sfl_coordinate_grids` share one
  equilibrium: $R_0/a = 1.7$, $\kappa = 2$, $\delta = 0.45$. The surfaces are identical and only the
  angle changes. A test checks this.
* **Different Fourier costs.** In `sfl_fourier_convergence`, one outboard-localised, axisymmetric
  perturbation needs anywhere from 9 to 26 poloidal harmonics, depending on the angle it is expanded
  in. Moved inboard, the ranking reverses: which angle is compact depends on where the structure sits.
  For $n \ne 0$, the toroidal shift $\nu$ of every angle except PEST couples harmonics further. The
  figure leaves that out.
* **Only PEST keeps $\phi$.** Keeping the geometric $\phi$ forces $\mathcal{J} \propto R^2$, so every
  other member has $\zeta = \phi + \nu$.
* **Boozer ≈ PEST here.** The two nearly coincide at this $B_p \ll B_\phi$, where $B^2 \propto R^{-2}$.
* **COCOS is not a coordinate choice.** It fixes signs and orientations across every node of the
  taxonomy, independently of which angle is chosen.


### Toroidal shift, action angles, validity, and COCOS

Every straight-field-line angle except PEST needs its own toroidal angle $\zeta = \phi + \nu$.
`vaft.formula.equilibrium.sfl_toroidal_angle_shift` gives the shift as $\nu = q(\theta_\mathrm{sfl} -
\theta_\mathrm{PEST})$, which follows from $d\phi = q\,d\theta_\mathrm{PEST}$ and $d\zeta = q\,d\theta_\mathrm{sfl}$
along a field line. For a toroidal mode number $n \neq 0$, a mode aligned with the nearest rational surface
$q = m_0/n$, read at fixed $\zeta$, has in every angle the $n = 0$ spectrum moved to $m \approx m_0$ with its width
unchanged. `sfl_fourier_convergence(n=2)` shows this: the shift $\nu$ is what keeps such a mode compact. A
structure fixed in the geometric $\phi$ is instead moved by the angle-dependent $\nu$, and stays unshifted only
in PEST (`spectra_with_toroidal_mode`).

- `field_line_action_angle` follows one field line over a poloidal turn. Against the geometric angles
  $(\phi, \vartheta)$ it bends; against $(\zeta, \theta_\mathrm{PEST})$ it is the straight line of slope $1/q$.
  Nested surfaces make the field-line flow integrable, so SFL coordinates are its action-angle variables; the
  action is the toroidal flux, and the poloidal flux is the Hamiltonian.
  Canonical SFL coordinates, which also give the guiding-centre Hamiltonian its canonical form, stay a branch of
  `sfl_coordinate_taxonomy`; no transformation is implemented here.
- `sfl_coordinate_validity` computes $|q|$ toward the last closed surface. On a limited Solov'ev equilibrium it
  settles; on a single-null one it grows as $-\ln(1 - \psi_N)$, because $B_p \to 0$ at the X-point and $\theta^*$
  degenerates there. Islands and stochastic fields have no global surfaces at all (see `magnetic_island` and
  `stochastic_layer`).
- `coordinates_vs_cocos` draws the coordinate choice and the COCOS convention as orthogonal axes: every
  combination is valid, and a coordinate system is not a COCOS convention.

DCON and GPEC use the generalized family (PEST, Boozer, Hamada, equal-arc, and $J \propto R^{p_R}/(B_p^{p_{B_p}}
B^{p_B})$). An input or output handled in VAFT should therefore keep four things together: the coordinate type,
its powers, the Fourier convention $e^{i(m\theta - n\zeta)}$, and where the mapping came from. Two analyses in
different SFL coordinates describe the same equilibrium with different harmonic content. DCON output
already keeps `jac_type` and the powers (`vaft.code.gpec`).

```python
vaft.diagram.sfl_fourier_convergence(n=2)
vaft.diagram.field_line_action_angle()
vaft.diagram.sfl_coordinate_validity()
vaft.diagram.coordinates_vs_cocos()
```

| | |
| --- | --- |
| ![n = 2]({{ '/assets/diagrams/sfl_fourier_convergence_n2.svg' | relative_url }}) | ![action angle]({{ '/assets/diagrams/field_line_action_angle.svg' | relative_url }}) |
| ![validity]({{ '/assets/diagrams/sfl_coordinate_validity.svg' | relative_url }}) | ![cocos]({{ '/assets/diagrams/coordinates_vs_cocos.svg' | relative_url }}) |

